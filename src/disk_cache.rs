//! A client-owned, byte-bounded cache for immutable objects.
use bytes::Bytes;
use lru::LruCache;
use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use tempfile::{NamedTempFile, TempDir, TempPath};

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
    files: LruCache<String, (TempPath, usize)>,
    bytes: usize,
}

impl DiskCache {
    fn new(store: &str, dir: &Path, max_bytes: usize) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let mut builder = tempfile::Builder::new();
        builder.prefix("datago-");
        #[cfg(unix)]
        builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
        let private_dir = builder.tempdir_in(dir)?;
        let index = Arc::new(Mutex::new(Index {
            pending: HashMap::new(),
            pending_bytes: 0,
            files: LruCache::unbounded(),
            bytes: 0,
        }));
        // At most one object can wait behind the active write.
        let (writes, reads) = mpsc::sync_channel(1);
        let writer_index = index.clone();
        std::thread::Builder::new()
            .name("datago-cache".into())
            .spawn(move || write_objects(private_dir, max_bytes, writer_index, reads))?;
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
        let (path, size) = index.files.get(key)?;
        let size = *size;
        // Open under the lock so eviction cannot remove the file before this read.
        let file = fs::File::open(path);
        drop(index);
        let mut bytes = Vec::with_capacity(size);
        (file.ok()?.read_to_end(&mut bytes).ok()? == size).then(|| bytes.into())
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
        // Apply backpressure to this loader if the writer and its queue are both busy.
        if self.writes.send((key.into(), bytes)).is_err() {
            let mut index = self.index.lock().unwrap();
            index.pending.remove(key);
            index.pending_bytes -= size;
        }
    }
}

fn write_objects(
    dir: TempDir,
    max_bytes: usize,
    index: Arc<Mutex<Index>>,
    writes: mpsc::Receiver<(String, Bytes)>,
) {
    for (key, bytes) in writes {
        let size = bytes.len();
        {
            let mut index = index.lock().unwrap();
            if let Some((_, old_size)) = index.files.pop(&key) {
                index.bytes -= old_size;
            }
            while index.bytes > max_bytes - size {
                let (_, (_, evicted)) = index.files.pop_lru().unwrap();
                index.bytes -= evicted;
            }
        }
        let result = NamedTempFile::new_in(dir.path()).and_then(|mut file| {
            file.write_all(&bytes)?;
            Ok(file.into_temp_path())
        });
        let mut index = index.lock().unwrap();
        index.pending.remove(&key);
        index.pending_bytes -= size;
        match result {
            Ok(path) => {
                index.files.put(key, (path, size));
                index.bytes += size;
            }
            Err(error) => log::warn!("could not cache {key}: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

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
            let (path, _) = index.files.peek("a").unwrap();
            fs::write(path, b"x").unwrap();
        }
        assert!(cache.get("a").is_none());
        insert("a", b"aa");
        assert_eq!(cache.get("a").unwrap(), &b"aa"[..]);
    }
}
