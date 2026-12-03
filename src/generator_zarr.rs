//! Read a Zarr array as one sample or one sample per leading-axis index.
use crate::disk_cache::{DiskCache, JobCache};
use crate::source::{check_partition, default_world_size, LoadError, Source};
use crate::structs::{ArrayPayload, ImagePayload, PythonImagePayload, Sample};
use rand::Rng;
use serde::Deserialize;
use std::collections::HashMap;
use std::future::Future;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use zarrs::array::{Array, ArrayShardedExt, ChunkCache, ChunkCacheDecodedLruSizeLimit};
use zarrs::array_subset::ArraySubset;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::storage_adapter::async_to_sync::{
    AsyncToSyncBlockOn, AsyncToSyncStorageAdapter,
};
use zarrs::storage::{
    MaybeBytesIterator, ReadableStorage, ReadableStorageTraits, StorageError, StoreKey,
};
use zarrs_object_store::object_store::{aws::AmazonS3Builder, path::Path, prefix::PrefixStore};
use zarrs_object_store::AsyncObjectStore;

#[derive(Deserialize)]
pub(crate) struct Config {
    store: String,
    array: String,
    #[serde(default = "default_whole_array")]
    whole_array: bool,
    cache_dir: Option<PathBuf>,
    cache_max_bytes: Option<NonZeroUsize>,
    #[serde(default)]
    random_sampling: bool,
    #[serde(default)]
    rank: usize,
    #[serde(default = "default_world_size")]
    world_size: usize,
}

fn default_whole_array() -> bool {
    true
}

pub(crate) struct ZarrSource {
    config: Config,
    array: Arc<Array<dyn ReadableStorageTraits>>,
    cache: Option<Arc<ChunkCacheDecodedLruSizeLimit>>,
    dtype: String,
    storage_failure: Arc<OnceLock<String>>,
}

// Per-pass budget for retained decoded chunks, separate from in-flight samples.
const CACHE_BYTES: u64 = 16 * 1024 * 1024;

fn shared_chunk_cache(
    array: &Arc<Array<dyn ReadableStorageTraits>>,
    stride: usize,
) -> Option<Arc<ChunkCacheDecodedLruSizeLimit>> {
    // Preserve partial reads for sharded stores and avoid caching chunks that
    // this rank only visits once. Check uniform chunk size before opting in.
    if array.is_sharded()
        || array.chunk_grid().create_metadata().name() != "regular"
        || array.shape().contains(&0)
        || array.codecs().bytes_to_bytes_codecs().is_empty()
    {
        return None;
    }
    let shape = array.chunk_shape(&vec![0; array.dimensionality()]).ok()?;
    if shape[0].get().min(array.shape()[0]) <= stride as u64 {
        return None;
    }
    let chunk_bytes = shape
        .iter()
        .try_fold(array.data_type().fixed_size()? as u64, |bytes, dim| {
            bytes.checked_mul(dim.get())
        })?;
    // One slice intersects a single leading-axis chunk and the entire trailing grid.
    let slice_chunk_bytes = array.chunk_grid_shape()[1..]
        .iter()
        .copied()
        .try_fold(chunk_bytes, u64::checked_mul)?;
    (slice_chunk_bytes <= CACHE_BYTES).then(|| {
        Arc::new(ChunkCacheDecodedLruSizeLimit::new(
            array.clone(),
            CACHE_BYTES,
        ))
    })
}

impl Source<JobCache> for ZarrSource {
    const NAME: &'static str = "zarr";
    type Config = Config;
    type Item = u64;

    fn new(config: Config, job: &JobCache) -> Result<Self, String> {
        check_partition(config.rank, config.world_size)?;
        let path = format!("/{}", config.array.trim_matches('/'));
        let store = open_store(&config, job)
            .map_err(|e| format!("cannot open store {}: {e}", config.store))?;
        let storage_failure = Arc::new(OnceLock::new());
        let store: ReadableStorage = if config.store.starts_with("s3://") {
            Arc::new(S3ReadMonitor {
                store,
                failure: storage_failure.clone(),
            })
        } else {
            store
        };
        let array = Array::open(store, &path)
            .map_err(|e| format!("cannot open {path} in {}: {e}", config.store))?;
        if !config.whole_array && array.shape().is_empty() {
            return Err("array needs a leading sample axis".into());
        }
        let dtype = array.data_type().name();
        if !matches!(
            dtype.as_str(),
            "int8"
                | "int16"
                | "int32"
                | "int64"
                | "uint8"
                | "uint16"
                | "uint32"
                | "uint64"
                | "float16"
                | "float32"
                | "float64"
                | "bool"
        ) {
            return Err(format!("unsupported array dtype {dtype}"));
        }
        let array = Arc::new(array);
        let cache = if config.whole_array {
            None
        } else {
            shared_chunk_cache(&array, config.world_size)
        };
        Ok(Self {
            cache,
            config,
            array,
            dtype,
            storage_failure,
        })
    }

    async fn enumerate(&self, items: kanal::Sender<u64>) -> Result<(), String> {
        let count = if self.config.whole_array {
            1
        } else {
            self.array.shape()[0]
        };
        let stride = self.config.world_size as u64;
        let mut swaps = HashMap::new();
        for mut index in (self.config.rank as u64..count).step_by(self.config.world_size) {
            if self.config.random_sampling {
                // Lazy Fisher-Yates on this rank's indices. A limited pass only stores
                // the swaps it needs, even for arrays with billions of slices.
                let offset = rand::rng().random_range(0..=(count - 1 - index) / stride);
                let current = swaps.remove(&index).unwrap_or(index);
                index = if offset == 0 {
                    current
                } else {
                    let pick = index + offset * stride;
                    swaps.insert(pick, current).unwrap_or(pick)
                };
            }
            if items.as_async().send(index).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    async fn load(&self, index: u64) -> Result<Sample, LoadError> {
        let array = self.array.clone();
        let cache = self.cache.clone();
        let path = self.config.array.trim_matches('/');
        let (id, shape, subset) = if self.config.whole_array {
            (format!("/{path}"), array.shape(), array.subset_all())
        } else {
            let mut ranges: Vec<_> = array.shape().iter().map(|&len| 0..len).collect();
            ranges[0] = index..index + 1;
            (
                format!("{path}/{index}"),
                &array.shape()[1..],
                ArraySubset::new_with_ranges(&ranges),
            )
        };
        let shape = shape.to_vec();
        let data = tokio::task::spawn_blocking(move || {
            if subset.is_empty() {
                return Ok(Vec::new());
            }
            let bytes = match cache {
                Some(cache) => {
                    Arc::unwrap_or_clone(cache.retrieve_array_subset(&subset, &Default::default())?)
                }
                None => array.retrieve_array_subset(&subset)?,
            };
            Ok::<_, zarrs::array::ArrayError>(bytes.into_fixed()?.into_owned())
        })
        .await;
        let result = match data {
            Ok(result) => result,
            Err(e) if e.is_panic() => std::panic::resume_unwind(e.into_panic()),
            Err(e) => {
                log::warn!("Zarr read {id} cancelled: {e}");
                return Err(LoadError::Skip);
            }
        };
        if let Some(failure) = self.storage_failure.get() {
            return Err(LoadError::Fatal(format!(
                "S3 read failed for array /{path} in {}: {failure}",
                self.config.store
            )));
        }
        let bytes = result.map_err(|error| {
            log::warn!("skipping Zarr sample {id}: {error}");
            LoadError::Skip
        })?;
        Ok(Sample {
            id,
            source: Self::NAME.into(),
            array: Some(ArrayPayload {
                data: Arc::new(bytes),
                shape,
                dtype: self.dtype.clone(),
            }),
            image: PythonImagePayload::new(ImagePayload::default()),
            additional_images: Default::default(),
            masks: Default::default(),
            attributes: Default::default(),
            tags: vec![],
            coca_embedding: vec![],
            duplicate_state: 0,
            latents: Default::default(),
        })
    }
}

fn open_store(
    config: &Config,
    job: &JobCache,
) -> Result<ReadableStorage, Box<dyn std::error::Error>> {
    let location = &config.store;
    let settings = match (&config.cache_dir, config.cache_max_bytes) {
        (None, None) => None,
        (Some(dir), Some(size)) => Some((dir, size.get())),
        _ => return Err("set both cache_dir and cache_max_bytes".into()),
    };
    if !location.starts_with("s3://") {
        if settings.is_some() {
            return Err("cache_dir requires an S3 store".into());
        }
        return Ok(Arc::new(FilesystemStore::new(location)?));
    }
    let url = url::Url::parse(location)?;
    let bucket = AmazonS3Builder::from_env()
        .with_bucket_name(url.host_str().ok_or("S3 URI needs a bucket name")?)
        .build()?;
    let prefix = Path::from_url_path(url.path())?;
    let store = AsyncObjectStore::new(PrefixStore::new(bucket, prefix));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let store: ReadableStorage = Arc::new(AsyncToSyncStorageAdapter::new(
        Arc::new(store),
        S3Runtime(Some(runtime)),
    ));
    if let Some((dir, size)) = settings {
        match job.open(location, dir, size) {
            Ok(cache) => return Ok(Arc::new(CachedStore { store, cache })),
            Err(error) => log::warn!("could not open disk cache in {}: {error}", dir.display()),
        }
    }
    Ok(store)
}

struct CachedStore {
    store: ReadableStorage,
    cache: Arc<DiskCache>,
}

impl ReadableStorageTraits for CachedStore {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let mut ranges = ranges.peekable();
        let first = ranges.next();
        if first != Some(ByteRange::FromStart(0, None)) || ranges.peek().is_some() {
            return self
                .store
                .get_partial_many(key, Box::new(first.into_iter().chain(ranges)));
        }
        let bytes = match self.cache.get(key.as_str()) {
            Some(bytes) => Some(bytes),
            None => self
                .store
                .get(key)?
                .inspect(|bytes| self.cache.insert(key.as_str(), bytes.clone())),
        };
        Ok(bytes.map(|bytes| Box::new(std::iter::once(Ok(bytes))) as _))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.store.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.store.supports_get_partial()
    }
}

// Record errors at the store boundary: codecs and the shared chunk cache can
// wrap storage failures and decode failures in the same ArrayError variant.
struct S3ReadMonitor {
    store: ReadableStorage,
    failure: Arc<OnceLock<String>>,
}

impl S3ReadMonitor {
    fn record(&self, error: &StorageError) {
        self.failure.get_or_init(|| error.to_string());
    }
}

impl ReadableStorageTraits for S3ReadMonitor {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let result = self
            .store
            .get_partial_many(key, ranges)
            .inspect_err(|e| self.record(e))?;
        Ok(result
            .map(|bytes| Box::new(bytes.map(|part| part.inspect_err(|e| self.record(e)))) as _))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.store.size_key(key).inspect_err(|e| self.record(e))
    }

    fn supports_get_partial(&self) -> bool {
        self.store.supports_get_partial()
    }
}

// A single I/O thread drives S3 requests from the synchronous Zarr decoder.
struct S3Runtime(Option<tokio::runtime::Runtime>);

impl AsyncToSyncBlockOn for S3Runtime {
    fn block_on<F: Future>(&self, future: F) -> F::Output {
        let _guard = self.0.as_ref().unwrap().enter();
        futures::executor::block_on(future)
    }
}

impl Drop for S3Runtime {
    fn drop(&mut self) {
        // The last reader can be dropped inside the worker runtime.
        self.0.take().unwrap().shutdown_background();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zarrs::array::{codec::ZstdCodec, ArrayBuilder, DataType};
    use zarrs::storage::{
        storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter, store::MemoryStore,
    };

    #[test]
    fn slice_cache_budget_counts_every_intersecting_chunk() {
        let store: Arc<dyn ReadableStorageTraits> = Arc::new(MemoryStore::new());
        for (height, width, fits) in [(1024, 1024, true), (1025, 1024, false), (2048, 2048, false)]
        {
            let array = ArrayBuilder::new(
                vec![8, height, width],
                vec![4, 512, 512],
                DataType::Float32,
                0f32,
            )
            .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(1, false))])
            .build(store.clone(), "/")
            .unwrap();
            assert_eq!(
                shared_chunk_cache(&Arc::new(array), 1).is_some(),
                fits,
                "{height} x {width}"
            );
        }
    }

    #[test]
    fn disk_cache_preserves_shard_ranges() {
        use zarrs::storage::WritableStorageTraits;
        let remote = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
            MemoryStore::new(),
        )));
        let key = StoreKey::try_from("shard").unwrap();
        remote
            .set(&key, (0u8..100).collect::<Vec<_>>().into())
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = CachedStore {
            store: remote.clone(),
            cache: JobCache::default()
                .open("fixture", dir.path(), 1024)
                .unwrap(),
        };
        let ranges = [ByteRange::from(3..5), ByteRange::Suffix(1)];
        let bytes: Vec<_> = store
            .get_partial_many(&key, Box::new(ranges.into_iter()))
            .unwrap()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(bytes[0].as_ref(), [3, 4]);
        assert_eq!(bytes[1].as_ref(), [99]);
        assert_eq!(remote.bytes_read(), 3);
        assert!(store.cache.get(key.as_str()).is_none());
    }

    #[tokio::test]
    async fn concurrent_slices_read_each_shared_chunk_once() {
        let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
            MemoryStore::new(),
        )));
        let writer = ArrayBuilder::new(vec![8], vec![4], DataType::UInt8, 0u8)
            .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(1, false))])
            .build(store.clone(), "/")
            .unwrap();
        writer.store_metadata().unwrap();
        writer.store_chunk_elements(&[0], &[1u8, 2, 3, 4]).unwrap();
        writer.store_chunk_elements(&[1], &[5u8, 6, 7, 8]).unwrap();

        let backend: Arc<dyn ReadableStorageTraits> = store.clone();
        let array = Arc::new(Array::open(backend, "/").unwrap());
        let source = ZarrSource {
            config: Config {
                store: String::new(),
                cache_dir: None,
                cache_max_bytes: None,
                array: "/".into(),
                whole_array: false,
                random_sampling: false,
                rank: 0,
                world_size: 1,
            },
            cache: shared_chunk_cache(&array, 1),
            array,
            dtype: "uint8".into(),
            storage_failure: Default::default(),
        };
        store.reset();
        let samples = futures::future::join_all((0..8).map(|i| source.load(i))).await;
        for (i, sample) in samples.into_iter().enumerate() {
            assert_eq!(
                sample.unwrap().array.unwrap().data.as_slice(),
                &[i as u8 + 1]
            );
        }
        assert_eq!(store.reads(), 2);
    }
}
