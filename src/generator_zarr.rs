//! Stream whole Zarr arrays or leading-axis slices from one or more stores.
mod pixels;

use self::pixels::{ImageLayout, ImageSpec};
use crate::disk_cache::{CachedSourceConfig, DiskCache};
use crate::image_processing::{ARAwareTransform, ImageEncoding, PyramidalRescaleConfig};
use crate::source::{check_partition, default_world_size, CachedSourceContext, LoadError, Source};
use crate::structs::{ArrayPayload, ImagePayload, PythonImagePayload, Sample};
use futures::{stream, StreamExt};
use rand::{seq::SliceRandom, Rng};
use serde::Deserialize;
use std::collections::HashMap;
use std::future::Future;
use std::path::Path as LocalPath;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use zarrs::array::{
    Array, ArrayCreateError, ArrayShardedExt, ChunkCache, ChunkCacheDecodedLruSizeLimit,
};
use zarrs::array_subset::ArraySubset;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::storage_adapter::async_to_sync::{
    AsyncToSyncBlockOn, AsyncToSyncStorageAdapter,
};
use zarrs::storage::{
    AsyncMaybeBytesIterator, AsyncReadableStorage, AsyncReadableStorageTraits, MaybeBytes,
    MaybeBytesIterator, ReadableStorage, ReadableStorageTraits, StorageError, StoreKey,
};
use zarrs_object_store::object_store::{
    aws::{AmazonS3, AmazonS3Builder},
    path::Path,
    prefix::PrefixStore,
    ObjectStore,
};
use zarrs_object_store::AsyncObjectStore;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    store: String,
    image_layout: Option<ImageLayout>,
    #[serde(default = "default_array")]
    array: String,
    #[serde(default = "default_whole_array")]
    whole_array: bool,
    #[serde(default)]
    random_sampling: bool,
    seed: Option<u64>,
    #[serde(default)]
    rank: usize,
    #[serde(default = "default_world_size")]
    world_size: usize,
}

fn default_array() -> String {
    "0".into()
}

fn default_whole_array() -> bool {
    true
}

pub(crate) struct ZarrSource {
    config: Config,
    reader: Arc<StoreReader>,
    stores: Stores,
    collection: Arc<CollectionProgress>,
    pass: u64,
}

struct CollectionProgress {
    remaining: AtomicUsize,
    opened: AtomicBool,
    first_error: OnceLock<String>,
}

impl CollectionProgress {
    fn new(count: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(count),
            opened: AtomicBool::new(false),
            first_error: OnceLock::new(),
        }
    }

    fn record_open(&self) {
        self.opened.store(true, Ordering::Release);
        self.remaining.fetch_sub(1, Ordering::AcqRel);
    }

    fn record_skip(&self, reason: String, root: &str) -> LoadError {
        self.first_error.get_or_init(|| reason);
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1
            && !self.opened.load(Ordering::Acquire)
        {
            let detail = self
                .first_error
                .get()
                .map(|e| format!(": {e}"))
                .unwrap_or_default();
            LoadError::Fatal(format!("no readable Zarr stores found in {root}{detail}"))
        } else {
            LoadError::Skip
        }
    }
}

enum Stores {
    Single(Arc<OpenArray>),
    Many(Vec<StoreSpec>),
}

#[derive(Clone)]
pub(crate) struct StoreSpec {
    location: String,
    id: String,
}

pub(crate) enum Item {
    WholeStore(StoreSpec),
    Array(Arc<OpenArray>, Option<u64>),
}

struct StoreReader {
    image_layout: Option<ImageLayout>,
    transform: Arc<Option<ARAwareTransform>>,
    pyramidal_rescale: Option<PyramidalRescaleConfig>,
    encoding: ImageEncoding,
    path: String,
    whole_array: bool,
    s3: Mutex<S3Pool>,
    cache: Option<Arc<DiskCache>>,
}

pub(crate) struct OpenArray {
    image: Option<ImageSpec>,
    id: String,
    array: Arc<Array<dyn ReadableStorageTraits>>,
    cache: Option<Arc<ChunkCacheDecodedLruSizeLimit>>,
    dtype: String,
    storage_failure: Arc<OnceLock<String>>,
}

// Per-array budget for retained decoded chunks, separate from in-flight samples.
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

impl<'a> Source<CachedSourceContext<'a>> for ZarrSource {
    const NAME: &'static str = "zarr";
    type Config = CachedSourceConfig<Config>;
    type Item = Item;

    fn new(options: Self::Config, context: &CachedSourceContext<'_>) -> Result<Self, String> {
        let config = &options.source;
        check_partition(config.rank, config.world_size)?;
        let pyramidal_rescale = context.settings.pyramidal_rescale;
        if pyramidal_rescale.is_some() && config.image_layout.is_none() {
            return Err("pyramidal_rescale requires image_layout (chw or hwc)".into());
        }
        let mut s3 = S3Pool::new(context.settings.max_connections.max(1));
        let remote_store = config.store.starts_with("s3://");
        let is_manifest = config.store.ends_with(".txt")
            && (remote_store || !LocalPath::new(&config.store).is_dir());
        let manifest = is_manifest
            .then(|| read_manifest(&config.store, &mut s3))
            .transpose()
            .map_err(|e| format!("cannot read manifest {}: {e}", config.store))?;
        let remote = remote_store
            || manifest
                .as_ref()
                .is_some_and(|stores| stores.iter().any(|s| s.location.starts_with("s3://")));
        let transform = &context.settings.image_transform;
        let encoding = context.settings.encoding;
        let reader = Arc::new(StoreReader {
            image_layout: config.image_layout,
            transform: transform.clone(),
            pyramidal_rescale,
            encoding,
            path: format!("/{}", config.array.trim_matches('/')),
            whole_array: config.whole_array,
            s3: Mutex::new(s3),
            cache: options.cache(context.job_cache, remote.then_some(&config.store))?,
        });
        let config = options.source;
        let pass = context.settings.pass;
        let stores = if let Some(stores) = manifest {
            stores
        } else {
            match reader.open(&config.store, None, config.world_size) {
                Ok(array) => {
                    return Ok(Self {
                        config,
                        reader,
                        stores: Stores::Single(array),
                        collection: Arc::new(CollectionProgress::new(0)),
                        pass,
                    })
                }
                Err(OpenError::Missing(original)) => {
                    let stores = reader
                        .discover(&config.store)
                        .map_err(|e| format!("cannot list {}: {e}", config.store))?;
                    if stores.is_empty() {
                        return Err(original);
                    }
                    stores
                }
                Err(OpenError::Invalid(e) | OpenError::Fatal(e)) => return Err(e),
            }
        };
        let mut stores: Vec<_> = stores
            .into_iter()
            .skip(config.rank)
            .step_by(config.world_size)
            .collect();
        if config.random_sampling {
            stores.shuffle(&mut crate::source::sampling_rng(
                config.seed,
                pass,
                config.rank,
            ));
        }
        let collection = Arc::new(CollectionProgress::new(stores.len()));
        Ok(Self {
            reader,
            stores: Stores::Many(stores),
            collection,
            config,
            pass,
        })
    }

    async fn enumerate(&self, items: kanal::Sender<Item>) -> Result<(), String> {
        let items = items.to_async();
        match &self.stores {
            Stores::Single(array) => {
                let count = if self.config.whole_array {
                    1
                } else {
                    array.array.shape()[0]
                };
                for index in self.config.indices(count, self.pass) {
                    let index = (!self.config.whole_array).then_some(index);
                    if items.send(Item::Array(array.clone(), index)).await.is_err() {
                        break;
                    }
                }
            }
            Stores::Many(stores) if self.config.whole_array => {
                for store in stores {
                    if items.send(Item::WholeStore(store.clone())).await.is_err() {
                        break;
                    }
                }
            }
            Stores::Many(stores) => {
                // Open metadata concurrently, in enumeration order. Only queued/in-flight
                // slices retain the array and its decoded chunk cache.
                let mut opens = stream::iter(stores.iter().cloned())
                    .map(|store| {
                        let reader = self.reader.clone();
                        let collection = self.collection.clone();
                        let root = self.config.store.clone();
                        tokio::task::spawn_blocking(move || {
                            reader.open_child(&store, &collection, &root)
                        })
                    })
                    .buffered(self.max_tasks().max(1));
                while let Some(open) = opens.next().await {
                    let array = match open.map_err(|e| e.to_string())? {
                        Ok(array) => array,
                        Err(LoadError::Skip) => continue,
                        Err(LoadError::Fatal(e)) => return Err(e),
                    };
                    for index in 0..array.array.shape()[0] {
                        if items
                            .send(Item::Array(array.clone(), Some(index)))
                            .await
                            .is_err()
                        {
                            return Ok(());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    async fn load(&self, item: Item) -> Result<Sample, LoadError> {
        self.load_many(item, 1)
            .await?
            .into_iter()
            .next()
            .ok_or(LoadError::Skip)
    }

    async fn load_many(
        &self,
        item: Item,
        limit: usize,
    ) -> Result<
        impl IntoIterator<Item = Sample, IntoIter: Send> + Send + 'static + use<'a>,
        LoadError,
    > {
        let reader = self.reader.clone();
        let collection = self.collection.clone();
        let root = self.config.store.clone();
        let (id, data) = match item {
            Item::WholeStore(store) if store.location.starts_with("s3://") => {
                reader.load_async_whole(&store, &collection, &root).await?
            }
            item => tokio::task::spawn_blocking(move || match item {
                Item::WholeStore(store) => {
                    reader.open_child(&store, &collection, &root)?.read(None)
                }
                Item::Array(array, index) => array.read(index),
            })
            .await
            .map_err(|e| LoadError::Fatal(format!("Zarr load failed: {e}")))??,
        };
        let make_sample = |id: String, array: Option<ArrayPayload>, image: ImagePayload| Sample {
            id,
            source: Self::NAME.into(),
            array,
            image: PythonImagePayload::new(image),
            additional_images: Default::default(),
            masks: Default::default(),
            attributes: Default::default(),
            tags: vec![],
            coca_embedding: vec![],
            duplicate_state: 0,
            latents: Default::default(),
        };
        match data {
            SampleData::Array(array) => {
                Ok(vec![make_sample(id, Some(array), ImagePayload::default())])
            }
            SampleData::Image(spec, bytes) => {
                if let Some(pyramid) = self.reader.pyramidal_rescale {
                    let payloads = spec
                        .to_pyramidal_payloads(
                            bytes,
                            pyramid,
                            self.reader.encoding,
                            id.clone(),
                            limit,
                        )
                        .await
                        .map_err(|e| {
                            LoadError::Fatal(format!("cannot build pyramid for {id}: {e}"))
                        })?;
                    return Ok(payloads
                        .into_iter()
                        .map(|(tile_id, payload)| make_sample(tile_id, None, payload))
                        .collect());
                }
                let transform = self.reader.transform.clone();
                let encoding = self.reader.encoding;
                let payload = tokio::task::spawn_blocking(move || {
                    spec.to_payload(bytes, &transform, encoding)
                })
                .await
                .map_err(|e| LoadError::Fatal(format!("Zarr image task failed for {id}: {e}")))?
                .map_err(|e| {
                    log::warn!("skipping Zarr image {id}: {e}");
                    LoadError::Skip
                })?;
                Ok(vec![make_sample(id, None, payload)])
            }
        }
    }
}

impl Config {
    fn indices(&self, count: u64, pass: u64) -> impl Iterator<Item = u64> {
        let stride = self.world_size as u64;
        let mut rng = self
            .random_sampling
            .then(|| crate::source::sampling_rng(self.seed, pass, self.rank));
        let mut swaps = HashMap::new();
        (self.rank as u64..count)
            .step_by(self.world_size)
            .map(move |index| {
                let Some(rng) = rng.as_mut() else {
                    return index;
                };
                // Lazy Fisher-Yates only stores swaps for indices visited so far.
                let pick = index + rng.random_range(0..=(count - 1 - index) / stride) * stride;
                let current = swaps.remove(&index).unwrap_or(index);
                if pick == index {
                    current
                } else {
                    swaps.insert(pick, current).unwrap_or(pick)
                }
            })
    }
}

enum OpenError {
    Missing(String),
    Invalid(String),
    Fatal(String),
}

type StoreError = Box<dyn std::error::Error + Send + Sync>;

struct SampleSpec {
    id: String,
    dtype: String,
    image: Option<ImageSpec>,
}

impl StoreReader {
    fn sample_spec<S: ?Sized>(
        &self,
        array: &Array<S>,
        store_id: Option<&str>,
    ) -> Result<SampleSpec, String> {
        if !self.whole_array && array.shape().is_empty() {
            return Err("array needs a leading sample axis".into());
        }
        let dtype = validate_dtype(array.data_type().name())?;
        let shape = if self.whole_array {
            array.shape()
        } else {
            &array.shape()[1..]
        };
        let image = self
            .image_layout
            .map(|layout| ImageSpec::new(layout, shape, &dtype, self.encoding))
            .transpose()?;
        if let (Some(spec), Some(pyramid)) = (image, self.pyramidal_rescale) {
            spec.check_tile_size(pyramid.img_size)?;
        }
        let id = match store_id {
            Some(store) if self.path == "/" => store.into(),
            Some(store) => format!("{store}{}", self.path),
            None if self.whole_array => self.path.clone(),
            None => self.path.trim_start_matches('/').into(),
        };
        Ok(SampleSpec { id, dtype, image })
    }

    async fn load_async_whole(
        &self,
        spec: &StoreSpec,
        collection: &CollectionProgress,
        root: &str,
    ) -> Result<(String, SampleData), LoadError> {
        let failure = Arc::new(OnceLock::new());
        let storage = self
            .async_storage(&spec.location, failure.clone(), self.cache.as_ref())
            .map_err(|error| match error {
                OpenError::Fatal(e) => LoadError::Fatal(e),
                OpenError::Missing(e) | OpenError::Invalid(e) => {
                    log::warn!("skipping Zarr store {}: {e}", spec.location);
                    collection.record_skip(e, root)
                }
            })?;
        let array = Array::async_open(storage, &self.path)
            .await
            .map_err(|error| {
                if let Some(e) = failure.get() {
                    return LoadError::Fatal(e.clone());
                }
                let message = format!("cannot open {} in {}: {error}", self.path, spec.location);
                log::warn!("skipping Zarr store {}: {message}", spec.location);
                collection.record_skip(message, root)
            })?;
        let SampleSpec { id, dtype, image } =
            self.sample_spec(&array, Some(&spec.id)).map_err(|e| {
                log::warn!("skipping Zarr store {}: {e}", spec.location);
                collection.record_skip(e, root)
            })?;
        collection.record_open();
        let subset = array.subset_all();
        let result = if subset.is_empty() {
            Ok(Vec::new())
        } else {
            array
                .async_retrieve_array_subset(&subset)
                .await
                .and_then(|bytes| Ok(bytes.into_fixed()?.into_owned()))
        };
        if let Some(failure) = failure.get() {
            return Err(LoadError::Fatal(failure.clone()));
        }
        let bytes = result.map_err(|error| {
            log::warn!("skipping Zarr sample {id}: {error}");
            LoadError::Skip
        })?;
        let data = match image {
            Some(spec) => SampleData::Image(spec, bytes),
            None => SampleData::Array(ArrayPayload {
                data: Arc::new(bytes),
                shape: array.shape().to_vec(),
                dtype,
            }),
        };
        Ok((id, data))
    }

    fn async_storage(
        &self,
        location: &str,
        failure: Arc<OnceLock<String>>,
        cache: Option<&Arc<DiskCache>>,
    ) -> Result<AsyncReadableStorage, OpenError> {
        let (name, prefix) = s3_location(location)
            .map_err(|e| OpenError::Invalid(format!("invalid S3 store {location}: {e}")))?;
        let bucket =
            self.s3.lock().unwrap().bucket(&name).map_err(|e| {
                OpenError::Fatal(format!("cannot initialize S3 for {location}: {e}"))
            })?;
        let client: Arc<dyn ObjectStore> = bucket.client.clone();
        let store = Arc::new(AsyncObjectStore::new(PrefixStore::new(client, prefix)));
        let mut store: AsyncReadableStorage = Arc::new(AsyncS3Store {
            store,
            runtime: bucket.runtime,
        });
        if let Some(cache) = cache {
            store = Arc::new(AsyncCachedStore {
                store,
                cache: cache.clone(),
                namespace: location.trim_end_matches('/').into(),
            });
        }
        Ok(Arc::new(AsyncS3ReadMonitor {
            store,
            failure,
            context: format!("S3 read failed for array {} in {location}", self.path),
        }))
    }

    fn open_child(
        &self,
        spec: &StoreSpec,
        collection: &CollectionProgress,
        root: &str,
    ) -> Result<Arc<OpenArray>, LoadError> {
        match self.open(&spec.location, Some(&spec.id), 1) {
            Ok(array) => {
                collection.record_open();
                Ok(array)
            }
            Err(OpenError::Fatal(e)) => Err(LoadError::Fatal(e)),
            Err(OpenError::Missing(e) | OpenError::Invalid(e)) => {
                log::warn!("skipping Zarr store {}: {e}", spec.location);
                Err(collection.record_skip(e, root))
            }
        }
    }

    fn open(
        &self,
        location: &str,
        store_id: Option<&str>,
        stride: usize,
    ) -> Result<Arc<OpenArray>, OpenError> {
        let failure = Arc::new(OnceLock::new());
        let store = self.storage(location, failure.clone())?;
        let array = Array::open(store.clone(), &self.path).map_err(|error| {
            let message = format!("cannot open {} in {location}: {error}", self.path);
            if let Some(e) = failure.get() {
                return OpenError::Fatal(if store_id.is_none() {
                    message
                } else {
                    e.clone()
                });
            }
            // A v3 group and array both have zarr.json. A group at the requested
            // path can also be a directory containing child stores.
            if matches!(error, ArrayCreateError::MissingMetadata)
                || (store_id.is_none()
                    && matches!(
                        error,
                        ArrayCreateError::StorageError(StorageError::InvalidMetadata(..))
                    )
                    && zarrs::group::Group::open(store, &self.path).is_ok())
            {
                OpenError::Missing(message)
            } else {
                OpenError::Invalid(message)
            }
        })?;
        let SampleSpec { id, dtype, image } = self
            .sample_spec(&array, store_id)
            .map_err(OpenError::Invalid)?;
        let array = Arc::new(array);
        Ok(Arc::new(OpenArray {
            image,
            id,
            cache: if self.whole_array {
                None
            } else {
                shared_chunk_cache(&array, stride)
            },
            dtype,
            array,
            storage_failure: failure,
        }))
    }

    fn storage(
        &self,
        location: &str,
        failure: Arc<OnceLock<String>>,
    ) -> Result<ReadableStorage, OpenError> {
        if !location.starts_with("s3://") {
            let store = FilesystemStore::new(location)
                .map_err(|e| OpenError::Invalid(format!("cannot open store {location}: {e}")))?;
            return Ok(Arc::new(store));
        }
        // Slice decoders block outside Tokio. Reuse the async request and error
        // handling, but keep cache reads on the calling blocking thread.
        let remote = self.async_storage(location, failure, None)?;
        let mut store: ReadableStorage =
            Arc::new(AsyncToSyncStorageAdapter::new(remote, BlockingReader));
        if let Some(cache) = &self.cache {
            store = Arc::new(CachedStore {
                store,
                cache: cache.clone(),
                namespace: location.trim_end_matches('/').into(),
            });
        }
        Ok(store)
    }

    fn discover(&self, location: &str) -> Result<Vec<StoreSpec>, StoreError> {
        let mut stores = Vec::new();
        if location.starts_with("s3://") {
            let (name, prefix) = s3_location(location)?;
            let bucket = self.s3.lock().unwrap().bucket(&name)?;
            let listing = match bucket.block_on(bucket.client.list_with_delimiter(Some(&prefix))) {
                Ok(listing) => listing,
                Err(zarrs_object_store::object_store::Error::NotFound { .. }) => return Ok(stores),
                Err(e) => return Err(e.into()),
            };
            for child in listing.common_prefixes {
                if let Some(name) = child.filename().filter(|s| s.ends_with(".zarr")) {
                    let mut uri = url::Url::parse(location)?;
                    uri.path_segments_mut()
                        .map_err(|_| "invalid S3 prefix")?
                        .pop_if_empty()
                        .push(name);
                    stores.push(StoreSpec {
                        location: uri.into(),
                        id: name.into(),
                    });
                }
            }
        } else {
            let entries = match std::fs::read_dir(location) {
                Ok(entries) => entries,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    return Ok(stores)
                }
                Err(e) => return Err(e.into()),
            };
            for entry in entries {
                let path = entry?.path();
                if let Some(name) = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|name| name.ends_with(".zarr") && path.is_dir())
                {
                    stores.push(StoreSpec {
                        location: path.to_string_lossy().into_owned(),
                        id: name.into(),
                    });
                }
            }
        }
        stores.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        Ok(stores)
    }
}

enum SampleData {
    Array(ArrayPayload),
    Image(ImageSpec, Vec<u8>),
}

impl OpenArray {
    fn read(&self, index: Option<u64>) -> Result<(String, SampleData), LoadError> {
        let array = &self.array;
        let (id, shape, subset) = if let Some(index) = index {
            let mut ranges: Vec<_> = array.shape().iter().map(|&len| 0..len).collect();
            ranges[0] = index..index + 1;
            (
                format!("{}/{index}", self.id),
                &array.shape()[1..],
                ArraySubset::new_with_ranges(&ranges),
            )
        } else {
            (self.id.clone(), array.shape(), array.subset_all())
        };
        let result = (|| {
            if subset.is_empty() {
                return Ok(Vec::new());
            }
            let bytes = match &self.cache {
                Some(cache) => {
                    Arc::unwrap_or_clone(cache.retrieve_array_subset(&subset, &Default::default())?)
                }
                None => array.retrieve_array_subset(&subset)?,
            };
            Ok::<_, zarrs::array::ArrayError>(bytes.into_fixed()?.into_owned())
        })();
        if let Some(failure) = self.storage_failure.get() {
            return Err(LoadError::Fatal(failure.clone()));
        }
        let bytes = result.map_err(|error| {
            log::warn!("skipping Zarr sample {id}: {error}");
            LoadError::Skip
        })?;
        let data = match self.image {
            Some(spec) => SampleData::Image(spec, bytes),
            None => SampleData::Array(ArrayPayload {
                data: Arc::new(bytes),
                shape: shape.to_vec(),
                dtype: self.dtype.clone(),
            }),
        };
        Ok((id, data))
    }
}

struct S3Pool {
    max_requests: usize,
    runtime: Option<Arc<S3Runtime>>,
    clients: HashMap<String, Arc<AmazonS3>>,
}

struct S3Bucket {
    client: Arc<AmazonS3>,
    runtime: Arc<S3Runtime>,
}

fn s3_location(location: &str) -> Result<(String, Path), StoreError> {
    let url = url::Url::parse(location)?;
    let name = url.host_str().ok_or("S3 URI needs a bucket name")?;
    Ok((name.into(), Path::from_url_path(url.path())?))
}

impl S3Pool {
    fn new(max_requests: usize) -> Self {
        Self {
            max_requests,
            runtime: None,
            clients: HashMap::new(),
        }
    }

    fn bucket(&mut self, name: &str) -> Result<S3Bucket, StoreError> {
        let client = match self.clients.entry(name.into()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert(Arc::new(
                AmazonS3Builder::from_env().with_bucket_name(name).build()?,
            )),
        };
        if self.runtime.is_none() {
            let workers = num_cpus::get().clamp(2, 4).min(self.max_requests.max(1));
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(workers)
                .enable_all()
                .build()?;
            self.runtime = Some(Arc::new(S3Runtime::new(runtime, self.max_requests)));
        }
        Ok(S3Bucket {
            client: client.clone(),
            runtime: self.runtime.as_ref().unwrap().clone(),
        })
    }
}

fn validate_dtype(dtype: String) -> Result<String, String> {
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
    Ok(dtype)
}

struct AsyncS3Store {
    store: Arc<AsyncObjectStore<PrefixStore<Arc<dyn ObjectStore>>>>,
    runtime: Arc<S3Runtime>,
}

#[async_trait::async_trait]
impl AsyncReadableStorageTraits for AsyncS3Store {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        let store = self.store.clone();
        let key = key.clone();
        self.runtime
            .run(1, async move { store.get(&key).await })
            .await
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let mut ranges = byte_ranges.peekable();
        let first = ranges.next();
        if first == Some(ByteRange::FromStart(0, None)) && ranges.peek().is_none() {
            let bytes = self.get(key).await?;
            return Ok(bytes.map(|b| stream::iter([Ok(b)]).boxed()));
        }
        let store = self.store.clone();
        let key = key.clone();
        let ranges: Vec<_> = first.into_iter().chain(ranges).collect();
        // object_store may issue concurrent GETs for non-contiguous ranges.
        // Reserve the entire batch atomically, splitting requests larger than
        // the pool so even a one-connection reader can make progress.
        let batch_size = self.runtime.max_requests;
        let parts = self
            .runtime
            .run(ranges.len().clamp(1, batch_size), async move {
                let mut parts = Vec::with_capacity(ranges.len());
                for batch in ranges.chunks(batch_size) {
                    let Some(results) = store
                        .get_partial_many(&key, Box::new(batch.iter().copied()))
                        .await?
                    else {
                        return Ok(None);
                    };
                    parts.extend(results.collect::<Vec<_>>().await);
                }
                Ok(Some(parts))
            })
            .await?;
        Ok(parts.map(|parts| stream::iter(parts).boxed()))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        let store = self.store.clone();
        let key = key.clone();
        self.runtime
            .run(1, async move { store.size_key(&key).await })
            .await
    }

    fn supports_get_partial(&self) -> bool {
        self.store.supports_get_partial()
    }
}

// Shared payloads require an immutable dataset version. Still consult the
// remote store for array metadata and permissions on every open.
fn is_metadata(key: &StoreKey) -> bool {
    matches!(
        key.as_str().rsplit('/').next(),
        Some("zarr.json" | ".zarray" | ".zattrs" | ".zgroup" | ".zmetadata")
    )
}

struct AsyncCachedStore {
    namespace: String,
    store: AsyncReadableStorage,
    cache: Arc<DiskCache>,
}

#[async_trait::async_trait]
impl AsyncReadableStorageTraits for AsyncCachedStore {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        if self.cache.is_shared() && is_metadata(key) {
            return self.store.get(key).await;
        }
        let cache_key = format!("{}/{}", self.namespace, key.as_str());
        let cache = self.cache.clone();
        let lookup_key = cache_key.clone();
        if let Ok(Some(bytes)) = tokio::task::spawn_blocking(move || cache.get(&lookup_key)).await {
            return Ok(Some(bytes));
        }
        let bytes = self.store.get(key).await?;
        if let Some(bytes) = &bytes {
            self.cache.insert(&cache_key, bytes.clone());
        }
        Ok(bytes)
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let mut ranges = byte_ranges.peekable();
        let first = ranges.next();
        if first != Some(ByteRange::FromStart(0, None)) || ranges.peek().is_some() {
            return self
                .store
                .get_partial_many(key, Box::new(first.into_iter().chain(ranges)))
                .await;
        }
        let bytes = self.get(key).await?;
        Ok(bytes.map(|b| stream::iter([Ok(b)]).boxed()))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.store.size_key(key).await
    }

    fn supports_get_partial(&self) -> bool {
        self.store.supports_get_partial()
    }
}

// Record failures before codecs can wrap them as decode errors.
struct AsyncS3ReadMonitor {
    context: String,
    store: AsyncReadableStorage,
    failure: Arc<OnceLock<String>>,
}

impl AsyncS3ReadMonitor {
    fn record(&self, error: &StorageError) {
        self.failure
            .get_or_init(|| format!("{}: {error}", self.context));
    }
}

#[async_trait::async_trait]
impl AsyncReadableStorageTraits for AsyncS3ReadMonitor {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.store.get(key).await.inspect_err(|e| self.record(e))
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let result = self
            .store
            .get_partial_many(key, byte_ranges)
            .await
            .inspect_err(|e| self.record(e))?;
        let failure = self.failure.clone();
        let context = self.context.clone();
        Ok(result.map(|bytes| {
            bytes
                .map(move |part| {
                    part.inspect_err(|e| {
                        failure.get_or_init(|| format!("{context}: {e}"));
                    })
                })
                .boxed()
        }))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.store
            .size_key(key)
            .await
            .inspect_err(|e| self.record(e))
    }

    fn supports_get_partial(&self) -> bool {
        self.store.supports_get_partial()
    }
}

fn read_manifest(location: &str, s3: &mut S3Pool) -> Result<Vec<StoreSpec>, StoreError> {
    let remote = location
        .starts_with("s3://")
        .then(|| url::Url::parse(location))
        .transpose()?;
    let bytes = if remote.is_some() {
        let (name, path) = s3_location(location)?;
        let bucket = s3.bucket(&name)?;
        bucket.block_on(async { bucket.client.get(&path).await?.bytes().await })?
    } else {
        std::fs::read(location)?.into()
    };
    let parent = LocalPath::new(location)
        .parent()
        .unwrap_or(LocalPath::new(""));
    std::str::from_utf8(&bytes)?
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|line| {
            let location = if line.starts_with("s3://") || LocalPath::new(line).is_absolute() {
                line.into()
            } else if let Some(base) = &remote {
                base.join(&format!("./{line}"))?.into()
            } else {
                parent.join(line).to_string_lossy().into_owned()
            };
            Ok(StoreSpec {
                location,
                id: line.trim_end_matches('/').into(),
            })
        })
        .collect()
}

struct CachedStore {
    namespace: String,
    store: ReadableStorage,
    cache: Arc<DiskCache>,
}

impl ReadableStorageTraits for CachedStore {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        if self.cache.is_shared() && is_metadata(key) {
            return self.store.get(key);
        }
        let cache_key = format!("{}/{}", self.namespace, key.as_str());
        match self.cache.get(&cache_key) {
            Some(bytes) => Ok(Some(bytes)),
            None => Ok(self
                .store
                .get(key)?
                .inspect(|bytes| self.cache.insert(&cache_key, bytes.clone()))),
        }
    }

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
        Ok(self
            .get(key)?
            .map(|bytes| Box::new(std::iter::once(Ok(bytes))) as _))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.store.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.store.supports_get_partial()
    }
}

struct BlockingReader;

impl AsyncToSyncBlockOn for BlockingReader {
    fn block_on<F: Future>(&self, future: F) -> F::Output {
        futures::executor::block_on(future)
    }
}

// One I/O runtime and request budget across all buckets in a pass.
struct S3Runtime {
    runtime: Option<tokio::runtime::Runtime>,
    permits: Arc<tokio::sync::Semaphore>,
    max_requests: usize,
}

struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl S3Runtime {
    fn new(runtime: tokio::runtime::Runtime, max_requests: usize) -> Self {
        Self {
            runtime: Some(runtime),
            permits: Arc::new(tokio::sync::Semaphore::new(max_requests)),
            max_requests,
        }
    }

    async fn run<F, T>(&self, requests: usize, future: F) -> Result<T, StorageError>
    where
        F: Future<Output = Result<T, StorageError>> + Send + 'static,
        T: Send + 'static,
    {
        let permits = self.permits.clone();
        let mut handle = AbortOnDrop(self.runtime.as_ref().unwrap().spawn(async move {
            let _permit = permits
                .acquire_many(requests as u32)
                .await
                .expect("S3 semaphore closed");
            future.await
        }));
        (&mut handle.0)
            .await
            .map_err(|e| StorageError::Other(format!("S3 I/O task failed: {e}")))?
    }
}

impl S3Bucket {
    fn block_on<F: Future>(&self, future: F) -> F::Output {
        let _guard = self.runtime.runtime.as_ref().unwrap().enter();
        futures::executor::block_on(future)
    }
}

impl Drop for S3Runtime {
    fn drop(&mut self) {
        // The last reader can be dropped inside the worker runtime.
        self.runtime.take().unwrap().shutdown_background();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zarrs::array::{codec::ZstdCodec, ArrayBuilder, DataType};
    use zarrs::storage::{
        storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter, store::MemoryStore,
    };

    fn write_image(store: &LocalPath, array: &str, value: u8) {
        let store = Arc::new(FilesystemStore::new(store).unwrap());
        let array = ArrayBuilder::new(vec![2, 2, 3], vec![2, 2, 3], DataType::UInt8, 0u8)
            .build(store, array)
            .unwrap();
        array.store_metadata().unwrap();
        let values: Vec<_> = (value..value + 12).collect();
        array.store_chunk_elements(&[0, 0, 0], &values).unwrap();
    }

    fn source(config: serde_json::Value) -> Result<ZarrSource, String> {
        ZarrSource::new(
            serde_json::from_value(config).unwrap(),
            &CachedSourceContext {
                settings: &crate::source::SourceContext {
                    image_transform: Arc::new(None),
                    pyramidal_rescale: None,
                    encoding: Default::default(),
                    max_connections: 1,
                    pass: 0,
                },
                job_cache: &Default::default(),
            },
        )
    }

    // Load in enumeration order so assertions on partitioning and shuffling
    // are independent of worker completion order.
    async fn samples(config: serde_json::Value) -> Vec<Sample> {
        let source = source(config).unwrap();
        let (tx, rx) = kanal::unbounded();
        source.enumerate(tx).await.unwrap();
        let mut samples = Vec::new();
        while let Ok(item) = rx.recv() {
            match source.load(item).await {
                Ok(sample) => samples.push(sample),
                Err(LoadError::Skip) => (),
                Err(LoadError::Fatal(e)) => panic!("{e}"),
            }
        }
        samples
    }

    #[tokio::test]
    async fn directory_partitions_stores_before_seeded_shuffle_and_reads_all_channels() {
        let dir = tempfile::tempdir().unwrap();
        for n in (0..12).rev() {
            write_image(&dir.path().join(format!("{n:02}.ome.zarr")), "/0", n * 12);
        }
        write_image(&dir.path().join("other/sub.zarr"), "/0", 200);
        std::fs::write(dir.path().join("file.zarr"), []).unwrap();
        for whole in [true, false] {
            for rank in 0..2 {
                let mut config =
                    serde_json::json!({"store": dir.path(), "rank": rank, "world_size": 2});
                if !whole {
                    config["whole_array"] = false.into();
                }
                let mut expected = Vec::new();
                for n in (rank..12).step_by(2) {
                    let store = format!("{n:02}.ome.zarr/0");
                    if whole {
                        expected.push((
                            store,
                            vec![2, 2, 3],
                            (n * 12..n * 12 + 12).collect::<Vec<u8>>(),
                        ));
                    } else {
                        for c in 0..2 {
                            let start = n * 12 + 6 * c;
                            expected.push((
                                format!("{store}/{c}"),
                                vec![2, 3],
                                (start..start + 6).collect(),
                            ));
                        }
                    }
                }
                let loaded: Vec<_> = samples(config.clone())
                    .await
                    .into_iter()
                    .map(|s| {
                        let a = s.array.unwrap();
                        (s.id, a.shape, a.data.to_vec())
                    })
                    .collect();
                assert_eq!(loaded, expected);
                config["random_sampling"] = true.into();
                let mut orders = Vec::new();
                for seed in [7, 7, 12] {
                    config["seed"] = seed.into();
                    let ids: Vec<_> = samples(config.clone())
                        .await
                        .into_iter()
                        .map(|s| s.id)
                        .collect();
                    let mut sorted = ids.clone();
                    sorted.sort();
                    assert_eq!(
                        sorted,
                        expected
                            .iter()
                            .map(|(id, _, _)| id.clone())
                            .collect::<Vec<_>>()
                    );
                    orders.push(ids);
                }
                assert_eq!(orders[0], orders[1]);
                assert_ne!(orders[0], orders[2]);
            }
        }
    }

    #[tokio::test]
    async fn local_manifest_resolves_relative_entries_and_skips_unreadable_stores() {
        let dir = tempfile::tempdir().unwrap();
        let absolute = dir.path().join("b/image.zarr");
        write_image(&absolute, "/", 20);
        write_image(&dir.path().join("a/image.zarr"), "/", 0);
        let broken = dir.path().join("broken.zarr");
        write_image(&broken, "/", 30);
        std::fs::write(broken.join("c/0/0/0"), [0]).unwrap();
        let manifest = dir.path().join("stores.txt");
        std::fs::write(
            &manifest,
            format!(
                "  a/image.zarr/  \nmissing.zarr\n\n{}\r\nbroken.zarr",
                absolute.display()
            ),
        )
        .unwrap();
        let config = serde_json::json!({"store": manifest, "array": "/"});
        let loaded = samples(config).await;
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].id, "a/image.zarr");
        assert_eq!(loaded[1].id, absolute.to_str().unwrap());
        assert_eq!(loaded[1].array.as_ref().unwrap().data[0], 20);
    }

    #[tokio::test]
    async fn direct_array_takes_precedence_and_missing_array_preserves_error() {
        let dir = tempfile::tempdir().unwrap();
        let config = serde_json::json!({"store": dir.path()});
        let err = source(config.clone()).err().unwrap();
        assert_eq!(
            err,
            format!(
                "cannot open /0 in {}: array metadata is missing",
                dir.path().display()
            )
        );
        write_image(dir.path(), "/0", 0);
        write_image(&dir.path().join("child.zarr"), "/0", 10);
        let loaded = samples(config).await;
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, "/0");
    }

    #[tokio::test]
    async fn txt_directory_is_a_store() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("image.txt");
        write_image(&store, "/0", 10);
        let loaded = samples(serde_json::json!({"store": store})).await;
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, "/0");
        assert_eq!(loaded[0].array.as_ref().unwrap().data[0], 10);
    }

    #[tokio::test]
    async fn v3_group_can_contain_child_stores_with_root_arrays() {
        let dir = tempfile::tempdir().unwrap();
        let group = zarrs::group::GroupBuilder::new()
            .build(Arc::new(FilesystemStore::new(dir.path()).unwrap()), "/")
            .unwrap();
        group.store_metadata().unwrap();
        write_image(&dir.path().join("child.zarr"), "/", 10);
        let loaded = samples(serde_json::json!({"store": dir.path(), "array": "/"})).await;
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, "child.zarr");
    }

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
            namespace: "example".into(),
            store: remote.clone(),
            cache: crate::disk_cache::JobCache::default()
                .open("fixture", dir.path(), 1024, None)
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
        assert!(store.cache.get("example/shard").is_none());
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
        let open = Arc::new(OpenArray {
            image: None,
            id: String::new(),
            cache: shared_chunk_cache(&array, 1),
            array,
            dtype: "uint8".into(),
            storage_failure: Default::default(),
        });
        store.reset();
        let samples = futures::future::join_all((0..8).map(|i| {
            let open = open.clone();
            tokio::task::spawn_blocking(move || open.read(Some(i)).unwrap())
        }))
        .await;
        for (i, sample) in samples.into_iter().enumerate() {
            let (_, SampleData::Array(array)) = sample.unwrap() else {
                panic!("expected an array sample");
            };
            assert_eq!(array.data.as_slice(), &[i as u8 + 1]);
        }
        assert_eq!(store.reads(), 2);
    }

    #[tokio::test]
    async fn shard_ranges_larger_than_request_budget_keep_order() {
        let client: Arc<dyn ObjectStore> =
            Arc::new(zarrs_object_store::object_store::memory::InMemory::new());
        client
            .put(&Path::from("shard"), b"abcdef".to_vec().into())
            .await
            .unwrap();
        let store = AsyncS3Store {
            store: Arc::new(AsyncObjectStore::new(PrefixStore::new(
                client,
                Path::default(),
            ))),
            runtime: Arc::new(S3Runtime::new(
                tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .build()
                    .unwrap(),
                1,
            )),
        };
        let key = StoreKey::try_from("shard").unwrap();
        let ranges = [ByteRange::Suffix(2), ByteRange::from(1..3)];
        let parts = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            store.get_partial_many(&key, Box::new(ranges.into_iter())),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .collect::<Vec<_>>()
        .await;
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].as_ref().unwrap().as_ref(), b"ef");
        assert_eq!(parts[1].as_ref().unwrap().as_ref(), b"bc");
    }

    #[tokio::test]
    async fn cancelling_async_s3_run_aborts_io_task_and_releases_permit() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let runtime = S3Runtime::new(rt, 1);
        let permits = &runtime.permits;
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();

        struct SignalDrop(Option<tokio::sync::oneshot::Sender<()>>);
        impl Drop for SignalDrop {
            fn drop(&mut self) {
                let _ = self.0.take().unwrap().send(());
            }
        }

        let mut task = Box::pin(runtime.run(1, async move {
            let _guard = SignalDrop(Some(dropped_tx));
            let _ = started_tx.send(());
            std::future::pending::<Result<(), StorageError>>().await
        }));
        // Drive until the spawned task holds the sole permit and awaits pending().
        assert!(futures::poll!(task.as_mut()).is_pending());
        started_rx.await.unwrap();
        assert!(permits.try_acquire().is_err());

        drop(task);
        tokio::time::timeout(std::time::Duration::from_secs(2), dropped_rx)
            .await
            .expect("spawned S3 task was not aborted on drop")
            .unwrap();
        // Wait briefly for the aborted task's permit drop to complete.
        let _permit = tokio::time::timeout(std::time::Duration::from_secs(2), permits.acquire())
            .await
            .expect("semaphore permit was not released after abort")
            .unwrap();
    }
}
