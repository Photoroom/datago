//! A client-owned, byte-bounded cache for immutable objects.
use bytes::Bytes;
use lru::LruCache;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use tempfile::tempfile_in;

/// Cache settings live beside the source's existing JSON fields.
pub(crate) struct CachedSourceConfig<T> {
    pub source: T,
    cache_dir: Option<PathBuf>,
    cache_max_bytes: Option<NonZeroUsize>,
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for CachedSourceConfig<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut map = serde_json::Map::<String, serde_json::Value>::deserialize(deserializer)?;
        let cache_dir = map
            .remove("cache_dir")
            .map(serde_json::from_value::<Option<PathBuf>>)
            .transpose()
            .map_err(serde::de::Error::custom)?
            .flatten();
        let cache_max_bytes = map
            .remove("cache_max_bytes")
            .map(serde_json::from_value::<Option<NonZeroUsize>>)
            .transpose()
            .map_err(serde::de::Error::custom)?
            .flatten();
        let source =
            T::deserialize(serde_json::Value::Object(map)).map_err(serde::de::Error::custom)?;
        Ok(Self {
            source,
            cache_dir,
            cache_max_bytes,
        })
    }
}

impl<T> CachedSourceConfig<T> {
    pub fn cache(
        &self,
        job: &JobCache,
        scope: Option<&str>,
    ) -> Result<Option<Arc<DiskCache>>, String> {
        match (&self.cache_dir, self.cache_max_bytes) {
            (None, None) => Ok(None),
            (Some(dir), Some(size)) => {
                let scope = scope.ok_or("cache_dir requires a remote store")?;
                Ok(job
                    .open(scope, dir, size.get())
                    .inspect_err(|e| {
                        log::warn!("could not open disk cache in {}: {e}", dir.display());
                    })
                    .ok())
            }
            _ => Err("set both cache_dir and cache_max_bytes".into()),
        }
    }
}

/// Keep a cache across passes of one client. A different store or budget starts cold.
#[derive(Default)]
pub(crate) struct JobCache(Mutex<Option<Arc<DiskCache>>>);

impl JobCache {
    pub(crate) fn open(
        &self,
        store: &str,
        dir: &Path,
        max_bytes: usize,
    ) -> io::Result<Arc<DiskCache>> {
        let mut slot = self.0.lock().unwrap();
        if let Some(cache) = slot.as_ref() {
            if cache.store == store && cache.dir == dir && cache.max_bytes == max_bytes {
                return Ok(cache.clone());
            }
        }
        let cache = Arc::new(DiskCache::new(store, dir, max_bytes)?);
        *slot = Some(cache.clone());
        Ok(cache)
    }
}

pub(crate) struct DiskCache {
    store: String,
    dir: PathBuf,
    max_bytes: usize,
    index: Arc<Mutex<Index>>,
    writes: mpsc::SyncSender<(String, Bytes)>,
}

struct Index {
    pending: HashMap<String, Bytes>,
    pending_bytes: usize,
    files: LruCache<String, (Arc<fs::File>, usize)>,
    bytes: usize,
    reserved: usize,
}

impl DiskCache {
    fn new(store: &str, dir: &Path, max_bytes: usize) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let index = Arc::new(Mutex::new(Index {
            pending: HashMap::new(),
            pending_bytes: 0,
            files: LruCache::unbounded(),
            bytes: 0,
            reserved: 0,
        }));
        // At most one object can wait behind the active write.
        let (writes, reads) = mpsc::sync_channel(1);
        let writer_index = index.clone();
        let writer_dir = dir.to_owned();
        std::thread::Builder::new()
            .name("datago-cache".into())
            .spawn(move || write_objects(writer_dir, max_bytes, writer_index, reads))?;
        Ok(Self {
            store: store.into(),
            dir: dir.into(),
            max_bytes,
            index,
            writes,
        })
    }

    pub(crate) fn get(&self, key: &str) -> Option<Bytes> {
        let mut index = self.index.lock().unwrap();
        if let Some(bytes) = index.pending.get(key) {
            return Some(bytes.clone());
        }
        let (file, size) = index.files.get(key)?;
        let size = *size;
        let mut file = CachedReader::new(file.clone());
        drop(index);
        let mut bytes = Vec::with_capacity(size);
        (file.read_to_end(&mut bytes).ok()? == size).then(|| bytes.into())
    }

    pub(crate) fn open_file(&self, key: &str) -> Option<CachedReader> {
        let mut index = self.index.lock().unwrap();
        let (file, size) = index.files.get(key)?;
        (file.metadata().ok()?.len() == *size as u64).then(|| CachedReader::new(file.clone()))
    }

    pub(crate) fn remove_file(&self, key: &str) {
        let mut index = self.index.lock().unwrap();
        if let Some((_, size)) = index.files.pop(key) {
            index.bytes -= size;
        }
    }

    pub(crate) fn stage(&self, length: Option<u64>) -> Option<CacheFile> {
        let length = usize::try_from(length.unwrap_or(0)).ok()?;
        CacheFile::new(&self.dir, self.index.clone(), self.max_bytes, length, false)
            .ok()
            .flatten()
    }

    pub(crate) fn insert(&self, key: &str, bytes: Bytes) {
        let size = bytes.len();
        if size == 0 || size > self.max_bytes {
            return;
        }
        let mut index = self.index.lock().unwrap();
        if index.pending.contains_key(key) || index.pending_bytes > self.max_bytes - size {
            return;
        }
        index.pending_bytes += size;
        index.pending.insert(key.into(), bytes.clone());
        drop(index);
        // A busy disk should cost a future cache hit, not stall this pass.
        if self.writes.try_send((key.into(), bytes)).is_err() {
            let mut index = self.index.lock().unwrap();
            index.pending.remove(key);
            index.pending_bytes -= size;
        }
    }
}

/// Each hit reads the anonymous file from its own offset, even during concurrent passes.
pub(crate) struct CachedReader {
    file: Arc<fs::File>,
    offset: u64,
}

impl CachedReader {
    fn new(file: Arc<fs::File>) -> Self {
        Self { file, offset: 0 }
    }
}

impl Read for CachedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(&*self.file, buf, self.offset)?;
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(&*self.file, buf, self.offset)?;
        self.offset += n as u64;
        Ok(n)
    }
}

/// A download becomes visible only after its consumer validates and publishes it.
pub(crate) struct CacheFile {
    file: Option<fs::File>,
    index: Arc<Mutex<Index>>,
    max_bytes: usize,
    size: usize,
    reserved: usize,
}

impl CacheFile {
    fn new(
        dir: &Path,
        index: Arc<Mutex<Index>>,
        max_bytes: usize,
        length: usize,
        evict: bool,
    ) -> io::Result<Option<Self>> {
        let mut cache = index.lock().unwrap();
        let space = max_bytes - cache.reserved;
        if length > space || (!evict && length.max(1) > space - cache.bytes) {
            return Ok(None);
        }
        while cache.bytes > space - length {
            let (_, (_, size)) = cache.files.pop_lru().unwrap();
            cache.bytes -= size;
        }
        cache.reserved += length;
        drop(cache);
        let mut stage = Self {
            file: None,
            index,
            max_bytes,
            size: 0,
            reserved: length,
        };
        stage.file = Some(tempfile_in(dir)?);
        Ok(Some(stage))
    }

    pub(crate) fn append(&mut self, bytes: &[u8]) -> io::Result<bool> {
        let Some(size) = self.size.checked_add(bytes.len()) else {
            return Ok(false);
        };
        if size > self.reserved {
            let extra = size - self.reserved;
            let mut index = self.index.lock().unwrap();
            if extra > self.max_bytes - index.bytes - index.reserved {
                return Ok(false);
            }
            index.reserved += extra;
            self.reserved = size;
        }
        self.file.as_mut().unwrap().write_all(bytes)?;
        self.size = size;
        Ok(true)
    }

    pub(crate) fn publish(mut self, key: String) {
        if self.size == 0 {
            return;
        }
        let mut index = self.index.lock().unwrap();
        let file = Arc::new(self.file.take().unwrap());
        if let Some((_, old_size)) = index.files.put(key, (file, self.size)) {
            index.bytes -= old_size;
        }
        index.bytes += self.size;
        index.reserved -= self.reserved;
        self.reserved = 0;
    }
}

impl Drop for CacheFile {
    fn drop(&mut self) {
        self.index.lock().unwrap().reserved -= self.reserved;
    }
}

fn write_objects(
    dir: PathBuf,
    max_bytes: usize,
    index: Arc<Mutex<Index>>,
    writes: mpsc::Receiver<(String, Bytes)>,
) {
    for (key, bytes) in writes {
        let result =
            CacheFile::new(&dir, index.clone(), max_bytes, bytes.len(), true).and_then(|stage| {
                if let Some(mut file) = stage {
                    file.append(&bytes)?;
                    file.publish(key.clone());
                }
                Ok(())
            });
        if let Err(error) = result {
            log::warn!("could not write disk cache entry: {error}");
        }
        let mut index = index.lock().unwrap();
        index.pending.remove(&key);
        index.pending_bytes -= bytes.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn concurrent_downloads_share_the_disk_budget_and_cancel_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let cache = DiskCache::new("fixture", dir.path(), 5).unwrap();
        let mut first = cache.stage(None).unwrap();
        let mut second = cache.stage(None).unwrap();
        assert!(first.append(b"abc").unwrap());
        assert!(!second.append(b"123").unwrap());
        assert!(cache.open_file("shard").is_none());
        drop(first);
        assert!(second.append(b"12345").unwrap());
        second.publish("shard".into());
        assert_eq!(cache.get("shard").unwrap(), &b"12345"[..]);
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }

    #[test]
    fn known_and_chunked_shards_only_use_remaining_space() {
        let dir = tempfile::tempdir().unwrap();
        let cache = DiskCache::new("fixture", dir.path(), 5).unwrap();
        let mut first = cache.stage(Some(3)).unwrap();
        assert!(cache.stage(Some(3)).is_none());
        assert!(first.append(b"abc").unwrap());
        first.publish("first".into());

        let mut chunked = cache.stage(None).unwrap();
        assert!(chunked.append(b"x").unwrap());
        assert!(!chunked.append(b"yz").unwrap());
        drop(chunked);
        let mut last = cache.stage(Some(2)).unwrap();
        assert!(last.append(b"yz").unwrap());
        last.publish("last".into());
        assert!(cache.stage(None).is_none());
        assert_eq!(cache.get("first").unwrap(), &b"abc"[..]);
        assert_eq!(cache.get("last").unwrap(), &b"yz"[..]);
    }

    #[test]
    fn evicts_by_bytes_and_recency_and_recovers_a_truncated_file() {
        let dir = tempfile::tempdir().unwrap();
        let cache = DiskCache::new("fixture", dir.path(), 5).unwrap();
        let insert = |key, value: &'static [u8]| {
            cache.insert(key, Bytes::from_static(value));
            let deadline = Instant::now() + Duration::from_secs(5);
            while !cache.index.lock().unwrap().pending.is_empty() {
                assert!(Instant::now() < deadline, "cache writer stalled");
                std::thread::sleep(Duration::from_millis(1));
            }
        };

        insert("a", b"aa");
        insert("b", b"bb");
        assert_eq!(cache.get("a").unwrap(), &b"aa"[..]);
        insert("c", b"ccc");
        insert("too-large", b"123456");
        assert!(cache.get("b").is_none());
        assert!(cache.get("too-large").is_none());
        assert_eq!(cache.get("c").unwrap(), &b"ccc"[..]);
        assert_eq!(cache.index.lock().unwrap().bytes, 5);

        {
            let index = cache.index.lock().unwrap();
            let (file, _) = index.files.peek("a").unwrap();
            file.set_len(1).unwrap();
        }
        assert!(cache.get("a").is_none());
        insert("a", b"aa");
        assert_eq!(cache.get("a").unwrap(), &b"aa"[..]);
    }
}
