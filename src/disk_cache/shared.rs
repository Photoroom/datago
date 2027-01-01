//! Optional shared cache for immutable, explicitly versioned objects.
//! All writers reserve space under the same advisory lock. The counter is
//! conservative: cancelled writes and replacements are reclaimed on the next
//! scan (startup or pressure). Reads need no lock because publication is atomic.
use super::CachedReader;
use openssl::sha::sha256;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;
use tempfile::NamedTempFile;

const HEADER: u64 = 8;

// A concurrent fork can keep an open file description alive even after
// we close our descriptor. Explicitly release the lock at the end of the
// session or write so the child cannot delay recovery or block writers.
struct LockFile {
    file: File,
}

impl LockFile {
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        Ok(Self { file })
    }
}

impl Drop for LockFile {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

pub(super) struct Shared {
    dir: PathBuf,
    scope: [u8; 32],
    budget: u64,
    // A shared lock for the lifetime of every rank using this directory.
    session: LockFile,
}

impl Shared {
    pub(super) fn open(
        root: &Path,
        store: &str,
        namespace: &str,
        budget: usize,
    ) -> io::Result<Arc<Self>> {
        let dir = root.join(".datago-v1");
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&dir) {
            Ok(()) => (),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
            Err(e) => return Err(e),
        }
        let metadata = dir.symlink_metadata()?;
        if !metadata.is_dir() {
            return Err(io::Error::other("expected a private cache directory"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if metadata.permissions().mode() & 0o077 != 0 {
                return Err(io::Error::other("shared cache directory must be private"));
            }
        }
        let cache = Arc::new(Self {
            session: LockFile::open(&dir.join("session"))?,
            dir,
            scope: sha256(&serde_json::to_vec(&(namespace, store))?),
            budget: budget as u64,
        });
        let mut lock = cache.lock()?;
        // The usage lock serializes opens, including the switch to a shared
        // lock. Only the first live rank needs to recover abandoned downloads.
        // Later crashes are also recovered on the next pressure scan.
        let session = &cache.session.file;
        match session.try_lock() {
            Ok(()) => {
                session.unlock()?;
                let used = cache.scan(cache.budget)?;
                lock.file.write_all(&used.to_le_bytes())?;
            }
            Err(fs::TryLockError::WouldBlock) => (),
            Err(fs::TryLockError::Error(e)) => return Err(e),
        }
        session.lock_shared()?;
        Ok(cache)
    }

    fn path(&self, key: &str) -> PathBuf {
        let mut hash = openssl::sha::Sha256::new();
        hash.update(&self.scope);
        hash.update(key.as_bytes());
        let mut name = String::with_capacity(64);
        for b in hash.finish() {
            let _ = write!(name, "{b:02x}");
        }
        self.dir.join(name)
    }

    fn lock(&self) -> io::Result<LockFile> {
        let lock = LockFile::open(&self.dir.join("usage"))?;
        lock.file.lock()?;
        Ok(lock)
    }

    // Only the caller holding the directory lock can create or rename files.
    // A live writer holds its own file lock throughout the download.
    fn scan(&self, target: u64) -> io::Result<u64> {
        let mut entries = Vec::new();
        let mut used = 0u64;
        let mut active = 0u64;
        for entry in self.dir.read_dir()? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !entry.file_type()?.is_file() {
                continue;
            }
            if name.starts_with(".tmp-") {
                let file = match File::open(entry.path()) {
                    Ok(file) => file,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e),
                };
                match file.try_lock() {
                    Ok(()) => {
                        // A cancelled NamedTempFile may unlink itself between
                        // opening the file and acquiring its lock.
                        if let Err(e) = fs::remove_file(entry.path()) {
                            if e.kind() != io::ErrorKind::NotFound {
                                return Err(e);
                            }
                        }
                    }
                    Err(fs::TryLockError::WouldBlock) => {
                        active += file.metadata()?.len().saturating_sub(HEADER)
                    }
                    Err(fs::TryLockError::Error(e)) => return Err(e),
                }
            } else if name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit()) {
                let meta = entry.metadata()?;
                let size = meta.len().saturating_sub(HEADER);
                used += size;
                entries.push((meta.modified()?, entry.path(), size));
            }
        }
        used += active;
        // Never evict useful data for a reservation that cannot fit.
        if active <= target && used > target {
            entries.sort_unstable();
            // Amortize scans on a full cache.
            let low_water = target.saturating_sub(self.budget / 20);
            for (_, path, size) in entries {
                if used <= low_water {
                    break;
                }
                fs::remove_file(path)?;
                used -= size;
            }
        }
        Ok(used)
    }

    fn reserve(&self, usage: &mut LockFile, extra: u64, evict: bool) -> io::Result<bool> {
        let lock = &mut usage.file;
        let mut bytes = [0; 8];
        lock.read_exact(&mut bytes)?;
        let mut used = u64::from_le_bytes(bytes);
        let Some(target) = self.budget.checked_sub(extra) else {
            return Ok(false);
        };
        if used > target {
            // Only evict for a known object size. A stream growing chunk by
            // chunk could flush the entire cache and still be too big to save.
            used = self.scan(if evict { target } else { self.budget })?;
            if used > target {
                return Ok(false);
            }
        }
        lock.rewind()?;
        lock.write_all(&(used + extra).to_le_bytes())?;
        Ok(true)
    }

    pub(super) fn stage(self: &Arc<Self>, length: usize) -> io::Result<Option<Stage>> {
        let mut lock = self.lock()?;
        let reserved = length as u64;
        if reserved > (i64::MAX as u64) - HEADER {
            return Ok(None);
        }
        if !self.reserve(&mut lock, reserved, true)? {
            return Ok(None);
        }
        let mut file = tempfile::Builder::new()
            .prefix(".tmp-")
            .tempfile_in(&self.dir)?;
        file.as_file().lock()?;
        file.as_file().set_len(HEADER + reserved)?;
        file.write_all(&[0; 8])?;
        Ok(Some(Stage {
            cache: self.clone(),
            file,
            reserved,
            size: 0,
        }))
    }

    pub(super) fn reader(&self, key: &str) -> Option<(CachedReader, usize)> {
        let mut file = File::open(self.path(key)).ok()?;
        let mut header = [0; 8];
        file.read_exact(&mut header).ok()?;
        let size = u64::from_le_bytes(header);
        let meta = file.metadata().ok()?;
        if size == 0 || size > self.budget || meta.len().checked_sub(HEADER) != Some(size) {
            return None;
        }
        let _ = file.set_modified(SystemTime::now());
        Some((
            CachedReader {
                file: Arc::new(file),
                offset: HEADER,
            },
            size as usize,
        ))
    }

    pub(super) fn remove(&self, key: &str) {
        if let Ok(_lock) = self.lock() {
            let _ = fs::remove_file(self.path(key));
        }
    }
}

pub(crate) struct Stage {
    cache: Arc<Shared>,
    file: NamedTempFile,
    reserved: u64,
    size: u64,
}

impl Stage {
    pub(super) fn append(&mut self, bytes: &[u8]) -> io::Result<bool> {
        let Some(size) = self.size.checked_add(bytes.len() as u64) else {
            return Ok(false);
        };
        if size > (i64::MAX as u64) - HEADER {
            return Ok(false);
        }
        if size > self.reserved {
            let mut lock = self.cache.lock()?;
            if !self.cache.reserve(&mut lock, size - self.reserved, false)? {
                return Ok(false);
            }
            self.file.as_file().set_len(HEADER + size)?;
            self.reserved = size;
        }
        self.file.write_all(bytes)?;
        self.size = size;
        Ok(true)
    }

    pub(super) fn publish(mut self, key: &str) -> io::Result<()> {
        if self.size == 0 {
            return Ok(());
        }
        self.file.rewind()?;
        self.file.write_all(&self.size.to_le_bytes())?;
        let _lock = self.cache.lock()?;
        self.file.as_file().set_len(HEADER + self.size)?;
        self.file.persist(self.cache.path(key))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn published_objects_are_scoped_and_truncation_is_a_miss() {
        let root = tempfile::tempdir().unwrap();
        let open = |store, version| Shared::open(root.path(), store, version, 32).unwrap();
        let a = open("store", "v1");
        let b = open("store", "v1");
        let mut file = a.stage(0).unwrap().unwrap();
        assert!(file.append(b"hello").unwrap());
        assert!(b.reader("key").is_none());
        file.publish("key").unwrap();
        let (mut reader, size) = b.reader("key").unwrap();
        assert_eq!(size, 5);
        assert!(open("other", "v1").reader("key").is_none());
        assert!(open("store", "v2").reader("key").is_none());
        let mut replacement = b.stage(5).unwrap().unwrap();
        replacement.append(b"world").unwrap();
        replacement.publish("key").unwrap();
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"hello");
        File::options()
            .write(true)
            .open(a.path("key"))
            .unwrap()
            .set_len(HEADER + 1)
            .unwrap();
        assert!(a.reader("key").is_none());
    }

    #[test]
    fn ranks_share_reservations_and_evict_previous_runs() {
        let root = tempfile::tempdir().unwrap();
        let open = || Shared::open(root.path(), "store", "version", 5).unwrap();
        let rank0 = open();
        let mut first = rank0.stage(3).unwrap().unwrap();
        // Startup must retain the unfinished, locked file.
        let rank1 = open();
        assert!(rank1.stage(3).unwrap().is_none());
        let mut other = rank1.stage(0).unwrap().unwrap();
        assert!(!other.append(b"123").unwrap());
        assert!(other.append(b"12").unwrap());
        first.append(b"abc").unwrap();
        first.publish("a").unwrap();
        other.publish("b").unwrap();
        assert!(rank1.reader("a").is_some());
        let restarted = open();
        let mut next = restarted.stage(5).unwrap().unwrap();
        next.append(b"12345").unwrap();
        next.publish("c").unwrap();
        assert!(rank1.reader("a").is_none());
        assert!(rank0.reader("b").is_none());
        assert!(rank0.reader("c").is_some());
        assert!(Shared::open(root.path(), "store", "version", 4)
            .unwrap()
            .reader("c")
            .is_none());
    }

    #[test]
    fn unknown_length_download_cannot_evict_completed_entries() {
        let root = tempfile::tempdir().unwrap();
        let cache = Shared::open(root.path(), "store", "version", 5).unwrap();
        let mut first = cache.stage(3).unwrap().unwrap();
        assert!(first.append(b"abc").unwrap());
        first.publish("cached").unwrap();

        // A stream without Content-Length may eventually exceed the whole budget.
        let mut stream = cache.stage(0).unwrap().unwrap();
        assert!(stream.append(b"12").unwrap());
        assert!(!stream.append(b"34").unwrap());
        assert!(cache.reader("cached").is_some());
        drop(stream);

        // Cancelled reservations are reclaimed even for the next unbounded stream.
        let mut next = cache.stage(0).unwrap().unwrap();
        assert!(next.append(b"12").unwrap());
    }

    #[test]
    fn joining_rank_reuses_the_counter_until_pressure_or_last_close() {
        let root = tempfile::tempdir().unwrap();
        let open = || Shared::open(root.path(), "store", "version", 10).unwrap();
        let first = open();
        // A cancelled reservation leaves a conservative count until a scan.
        drop(first.stage(10).unwrap().unwrap());
        let usage = || {
            let bytes = fs::read(root.path().join(".datago-v1/usage")).unwrap();
            u64::from_le_bytes(bytes.try_into().unwrap())
        };
        let second = open();
        assert_eq!(usage(), 10);
        drop(second.stage(3).unwrap().unwrap());
        assert_eq!(usage(), 3);
        // Like a child between fork and exec, keep a duplicate descriptor
        // open after the last rank exits. It must not keep the session alive.
        let _inherited = first.session.file.try_clone().unwrap();
        drop(first);
        drop(open());
        assert_eq!(usage(), 3, "the second rank still holds its session");
        drop(second);
        let _restarted = open();
        assert_eq!(usage(), 0);
    }

    #[test]
    fn inherited_descriptor_does_not_block_the_next_writer() {
        let root = tempfile::tempdir().unwrap();
        let cache = Shared::open(root.path(), "store", "version", 10).unwrap();
        let writer = cache.lock().unwrap();
        let _inherited = writer.file.try_clone().unwrap();
        let next = LockFile::open(&cache.dir.join("usage")).unwrap();
        assert!(matches!(
            next.file.try_lock(),
            Err(fs::TryLockError::WouldBlock)
        ));
        drop(writer);
        next.file.try_lock().unwrap();
    }

    #[test]
    fn startup_recovers_after_abrupt_worker_exit() {
        const CHILD: &str = "DATAGO_TEST_CACHE_CHILD_DIR";
        if let Some(dir) = std::env::var_os(CHILD) {
            let cache = Shared::open(Path::new(&dir), "store", "version", 10).unwrap();
            let mut file = cache.stage(10).unwrap().unwrap();
            file.append(b"partial").unwrap();
            std::process::exit(0);
        }
        let root = tempfile::tempdir().unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "disk_cache::shared::tests::startup_recovers_after_abrupt_worker_exit",
            ])
            .env(CHILD, root.path())
            .status()
            .unwrap();
        assert!(status.success());
        let dir = root.path().join(".datago-v1");
        let has_staging_file = || {
            dir.read_dir().unwrap().any(|e| {
                e.unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".tmp-")
            })
        };
        assert!(has_staging_file());
        let cache = Shared::open(root.path(), "store", "version", 10).unwrap();
        assert!(!has_staging_file());
        assert!(cache.stage(10).unwrap().is_some());
    }
}
