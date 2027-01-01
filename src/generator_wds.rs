use crate::disk_cache::{CacheFile, CachedSourceConfig, DiskCache};
use crate::image_processing::{ARAwareTransform, ImageEncoding};
use crate::source::CachedSourceContext;
use crate::source::{check_partition, default_world_size, LoadError, Source};
use crate::structs::{new_shared_client, BinaryFile, Sample, SharedClient, TarballSample};
use crate::worker_utils::{max_retries_from_env, max_tasks_from_env};
use crate::worker_wds;

use async_tar::Archive;
use log::{debug, error, info, warn};
use rand::seq::SliceRandom;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use bracoxide::explode;
use futures::io::BufReader;
use futures::AsyncReadExt;
use futures::StreamExt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use tokio_util::compat::TokioAsyncReadCompatExt;
use tokio_util::io::StreamReader;

fn default_reference_image_type() -> String {
    "jpg".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceWebDatasetConfig {
    pub url: String,

    #[serde(default = "default_reference_image_type")]
    pub reference_image_type: String,

    #[serde(default)]
    pub random_sampling: bool,
    pub seed: Option<u64>,

    #[serde(default)]
    pub concurrent_downloads: usize,

    #[serde(default)]
    pub auth_token: String,

    #[serde(default)]
    pub rank: usize,

    #[serde(default = "default_world_size")]
    pub world_size: usize,
}

fn hash_fn(key: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

// Match WebDataset's base_plus_ext: retain directories and split at the first
// dot in the final path component. Dots in directory names are part of the key.
pub(crate) fn key_and_field(path: &str) -> Option<(&str, &str)> {
    let filename = path.rsplit('/').next()?;
    let (stem, field) = filename.split_once('.')?;
    if stem.is_empty() {
        return None;
    }
    Some((&path[..path.len() - field.len() - 1], field))
}

struct ShardOutput<'a> {
    sender: &'a kanal::AsyncSender<TarballSample>,
    published: usize,
    skip: usize,
}

impl ShardOutput<'_> {
    async fn send(&mut self, sample: TarballSample) -> bool {
        if self.skip > 0 {
            self.skip -= 1;
            return true;
        }
        if self.sender.send(sample).await.is_err() {
            return false;
        }
        self.published += 1;
        true
    }
}

async fn pull_tarballs(
    shared_client: &SharedClient,
    cache: Option<&Arc<DiskCache>>,
    url: &str,
    config: &SourceWebDatasetConfig,
    output: &mut ShardOutput<'_>,
) -> Result<(), String> {
    if let Some(cache) = cache {
        let reader_cache = cache.clone();
        let key = url.to_owned();
        let file = tokio::task::spawn_blocking(move || reader_cache.open_file(&key))
            .await
            .ok()
            .flatten();
        if let Some(file) = file {
            let result = read_shard(
                blocking::Unblock::with_capacity(64 * 1024, file),
                url,
                config,
                output,
            )
            .await;
            if result.is_err() {
                // Removing a corrupt shared entry can wait for the directory lock.
                let cache = cache.clone();
                let key = url.to_owned();
                if let Err(e) = tokio::task::spawn_blocking(move || cache.remove_file(&key)).await {
                    log::warn!("cache removal task failed: {e}");
                }
            }
            return result.map(|_| ());
        }
    }
    debug!("dispatch_shards: downloading shard {url}");
    let auth_token = if config.auth_token.is_empty() {
        None
    } else {
        Some(config.auth_token.as_str())
    };
    // We use a shared client to make it possible to limit the number of outstanding connections
    let _permit = shared_client.semaphore.acquire().await;
    let mut request_builder = shared_client.client.get(url);
    if let Some(token) = auth_token {
        request_builder = request_builder.bearer_auth(token);
    }

    // Grab an async byte stream from the request, we'll try to untar the results on the fly
    let response = request_builder.send().await;
    let mut response = match response {
        Ok(resp) => resp,
        Err(e) => {
            error!("Failed to send request for {}: {}", url, e);
            return Err(format!("Failed to send request: {}", e));
        }
    };

    if !response.status().is_success() {
        error!(
            "Failed to download TarballSample {}: HTTP {}",
            url,
            response.status()
        );
        return Err(format!(
            "Failed to download TarballSample {}: HTTP {}",
            url,
            response.status()
        ));
    }

    let mut stage =
        if let Some(cache) = cache.filter(|_| response.status() == reqwest::StatusCode::OK) {
            let cache = cache.clone();
            let length = response.content_length();
            tokio::task::spawn_blocking(move || cache.stage(length))
                .await
                .ok()
                .flatten()
        } else {
            None
        };
    if stage.is_none() {
        let stream = response
            .bytes_stream()
            .map(|result| result.map_err(std::io::Error::other));
        return read_shard(StreamReader::new(stream).compat(), url, config, output)
            .await
            .map(|_| ());
    }
    let complete = {
        let stream = futures::stream::try_unfold(
            (&mut response, &mut stage),
            |(response, stage)| async move {
                Ok::<_, std::io::Error>(
                    shard_chunk(response, stage)
                        .await?
                        .map(|bytes| (bytes, (response, stage))),
                )
            },
        );
        read_shard(
            StreamReader::new(Box::pin(stream)).compat(),
            url,
            config,
            output,
        )
        .await?
    };
    // Once all samples are queued, the remaining HTTP body only determines cache admission.
    if complete {
        while stage.is_some() {
            match shard_chunk(&mut response, &mut stage).await {
                Ok(Some(_)) => continue,
                Ok(None) => {
                    let file = stage.take().unwrap();
                    let key = url.to_owned();
                    // Shared publication may wait on another rank's directory lock.
                    if let Err(e) = tokio::task::spawn_blocking(move || file.publish(key)).await {
                        log::warn!("cache publication task failed: {e}");
                    }
                }
                Err(_) => break,
            }
        }
    }
    Ok(())
}

async fn shard_chunk(
    response: &mut reqwest::Response,
    stage: &mut Option<CacheFile>,
) -> std::io::Result<Option<bytes::Bytes>> {
    let Some(bytes) = response.chunk().await.map_err(std::io::Error::other)? else {
        return Ok(None);
    };
    if let Some(mut file) = stage.take() {
        let bytes = bytes.clone();
        *stage = tokio::task::spawn_blocking(move || match file.append(&bytes) {
            Ok(true) => Some(file),
            Ok(false) => None,
            Err(error) => {
                warn!("could not cache shard: {error}");
                None
            }
        })
        .await
        .ok()
        .flatten();
    }
    Ok(Some(bytes))
}

async fn read_shard(
    reader: impl futures::AsyncRead + Unpin + Send + Sync,
    url: &str,
    config: &SourceWebDatasetConfig,
    output: &mut ShardOutput<'_>,
) -> Result<bool, String> {
    let archive = Archive::new(BufReader::new(reader));
    let mut entries = archive
        .entries()
        .map_err(|e| format!("Failed to fetch TarballSample: {e}"))?; // This returns a stream

    let mut current_sample_key: Option<String> = None;
    let mut current_files_for_sample = TarballSample::new(url.to_string());

    while let Some(entry_result) = entries.next().await {
        let mut entry =
            entry_result.map_err(|e| format!("Failed to read TarballSample entry: {e}"))?;

        let header_path = entry
            .path()
            .map_err(|e| format!("Error considering TarballSample content {e}"))?
            .into_owned();
        let filename = header_path.to_string_lossy().into_owned();

        let Some((entry_key, _)) = key_and_field(&filename) else {
            continue;
        };
        let entry_key = entry_key.to_owned();

        // If we have a > 1 world size, we need to dispatch the samples to the correct rank
        // We'll do this by hashing the key and checking if it matches our rank, we skip otherwise
        if config.world_size > 1 {
            let hash = hash_fn(&entry_key);
            let target_rank = (hash % config.world_size as u64) as usize;
            if target_rank != config.rank {
                continue;
            }
        }

        // If the key changes, the previous sample is complete
        if current_sample_key.is_none() {
            current_sample_key = Some(entry_key.clone());
        }
        if current_sample_key.as_ref() != Some(&entry_key) && !current_files_for_sample.is_empty() {
            // Sort the files in the sample so that the reference image is first
            // This will make sure that it is always processed first, and will serve as a reference
            // for the final aspect ratio bucket
            current_files_for_sample.content.sort_by_key(|file| {
                !key_and_field(&file.filename).is_some_and(|(_, field)| {
                    field.eq_ignore_ascii_case(&config.reference_image_type)
                })
            });

            if !output.send(current_files_for_sample).await {
                return Ok(false);
            }

            // Start a new sample
            current_files_for_sample = TarballSample::new(url.to_string());
            current_sample_key = Some(entry_key.clone());
        }

        let mut buffer = Vec::new();
        entry
            .read_to_end(&mut buffer)
            .await
            .map_err(|e| format!("Failed to read TarballSample {e}"))?; // Read the content of the current file

        current_files_for_sample.add(BinaryFile { filename, buffer });
        debug!(
            "dispatch_shards (streaming): processed entry {:?}, key: {:?}",
            Path::new(&current_files_for_sample.content.last().unwrap().filename)
                .file_name()
                .unwrap_or_default(),
            entry_key
        );
    }
    // Send the last collected sample if any
    if !current_files_for_sample.is_empty() && !output.send(current_files_for_sample).await {
        return Ok(false);
    }
    if output.skip > 0 {
        return Err(format!(
            "shard ended before replaying {} previously queued samples",
            output.skip
        ));
    }

    debug!("dispatch_shards (streaming): finished processing TarballSample {url}");
    Ok(true)
}

async fn pull_tarballs_task(
    shared_client: Arc<SharedClient>,
    cache: Option<Arc<DiskCache>>,
    url: serde_json::Value,
    retries: u8,
    samples_metadata_tx: kanal::Sender<TarballSample>,
    config: SourceWebDatasetConfig,
) -> Result<(), String> {
    let url = url.as_str().ok_or("shard URL must be a string")?;
    let mut output = ShardOutput {
        sender: samples_metadata_tx.as_async(),
        published: 0,
        skip: 0,
    };
    let mut last_error = String::new();

    for attempt in 1..=retries {
        if output.sender.is_disconnected() {
            return Ok(());
        }
        // A retry walks the same ordered shard, including the same rank filter.
        // Count successful queue sends, including work the decoder may skip.
        output.skip = output.published;
        let Err(error) =
            pull_tarballs(&shared_client, cache.as_ref(), url, &config, &mut output).await
        else {
            return Ok(());
        };
        debug!("Error pulling shard {url} on attempt {attempt}/{retries}: {error}");
        last_error = error;
    }
    Err(format!(
        "Failed to pull TarballSample {url} after {retries} attempts: {last_error}"
    ))
}

async fn get_url_list(
    shared_client: &Arc<SharedClient>,
    config: &SourceWebDatasetConfig,
) -> Result<Vec<serde_json::Value>, String> {
    let _permit = shared_client.semaphore.acquire().await;

    // Either ping the url to get the pages, or use the {...} syntax
    if config.url.contains("{") {
        // URL should look like this:
        // https://storage.googleapis.com/webdataset/testdata/publaynet-train-{000000..000009}.tar
        // We need to parse the URL and generate all the possible URLs
        // for instance https://storage.googleapis.com/webdataset/testdata/publaynet-train-000000.tar

        // Extract the pattern within curly braces
        let urls =
            explode(&config.url).map_err(|error| format!("invalid shard pattern: {error}"))?;

        Ok(urls
            .iter()
            .map(|url| serde_json::Value::String(url.clone()))
            .collect())
    } else {
        // Given the url, list all the available webdataset files
        let request = reqwest::Request::new(
            reqwest::Method::GET,
            Url::parse(&config.url).map_err(|e| format!("Failed parsing url: {e}"))?,
        );

        let response = shared_client
            .client
            .execute(request)
            .await
            .map_err(|e| format!("Failed parsing reply: {e}"))?
            .error_for_status()
            .map_err(|e| e.to_string())?;

        let response_text = response
            .text()
            .await
            .map_err(|e| format!("Failed parsing reply: {e}"))?;
        let response_json: serde_json::Value = serde_json::from_str(&response_text)
            .map_err(|error| format!("invalid shard listing: {error}"))?;

        // Parse all the "items" in the response
        if let Some(items) = response_json.get("items") {
            Ok(items
                .as_array()
                .ok_or("shard listing items must be an array")?
                .iter()
                .filter_map(|item| item.get("mediaLink").cloned())
                .collect())
        } else if response_json
            .get("kind")
            .and_then(serde_json::Value::as_str)
            == Some("storage#objects")
        {
            Ok(Vec::new()) // GCS omits items for an empty listing.
        } else {
            Err("shard listing must contain an items array".into())
        }
    }
}

async fn tasks_from_shards(
    shared_client: Arc<SharedClient>,
    cache: Option<Arc<DiskCache>>,
    samples_metadata_tx: kanal::Sender<TarballSample>,
    config: &SourceWebDatasetConfig,
    retries: u8,
    pass: u64,
) -> Result<(), String> {
    match get_url_list(&shared_client, config).await {
        Ok(mut task_list) => {
            // Shuffle the items if needed
            if config.random_sampling {
                task_list.shuffle(&mut crate::source::sampling_rng(
                    config.seed,
                    pass,
                    config.rank,
                ));
            }

            // Now submit all the tasks, making sure that not too many of them are in flight
            let mut tasks = tokio::task::JoinSet::new();
            let mut completed_shards = 0;

            info!("WDS: Using {} download tasks", config.concurrent_downloads);

            for url in task_list {
                // Escape out if the channel is closed
                if samples_metadata_tx.is_disconnected() {
                    debug!(
                        "dispatch_shards: channel is closed, enough samples probably. Bailing out"
                    );
                    break;
                }

                // All good, submit a new async task
                tasks.spawn(pull_tarballs_task(
                    shared_client.clone(),
                    cache.clone(),
                    url,
                    retries,
                    samples_metadata_tx.clone(),
                    config.clone(),
                ));

                // Some bookkeeping, to limit the number of tasks in flight
                // we'll wait for the first one to finish before adding a new one
                if tasks.len() >= config.concurrent_downloads {
                    match tasks.join_next().await {
                        Some(res) => {
                            match res.map_err(|error| format!("shard task failed: {error}"))? {
                                Ok(_) => {
                                    debug!("dispatch_shards: task completed successfully");
                                    completed_shards += 1;
                                }
                                Err(e) => {
                                    // Logging as debug, could be that channels are closed
                                    debug!("dispatch_shards: task returned error: {e:?}");
                                    return Err(e);
                                }
                            }
                        }
                        None => {
                            // Task was cancelled or panicked
                            error!("dispatch_shards: task was cancelled or panicked");
                        }
                    }
                }
            }

            // Consume all the remaining tasks
            while let Some(result) = tasks.join_next().await {
                match result.map_err(|error| format!("shard task failed: {error}"))? {
                    Ok(_) => {
                        debug!("dispatch_shards: task completed successfully");
                        completed_shards += 1;
                    }
                    Err(e) => {
                        debug!("dispatch_shards: task returned error: {e}");
                        return Err(e);
                    }
                }
            }

            // Bookkeeping and report
            if completed_shards == 0 {
                warn!("No shards processed from the bucket");
            }
            debug!("Processed {completed_shards} shards from the bucket");

            Ok(())
        }
        Err(e) => {
            warn!("Failed to get URL list: {e}");
            Err(e) // Return a JoinError with the error message
        }
    }
}

const DEFAULT_CONCURRENT_DOWNLOADS: usize = 8;
const PREFETCH_ITEMS_PER_DOWNLOAD: usize = 16;

/// Samples stored as groups of files in tar shards, streamed over HTTP.
pub(crate) struct WebDatasetSource {
    config: SourceWebDatasetConfig,
    cache: Option<Arc<DiskCache>>,
    http: Arc<SharedClient>,
    image_transform: Arc<Option<ARAwareTransform>>,
    encoding: ImageEncoding,
    retries: u8,
    pass: u64,
}

impl Source<CachedSourceContext<'_>> for WebDatasetSource {
    const NAME: &'static str = "WebDataset";
    type Config = CachedSourceConfig<SourceWebDatasetConfig>;
    /// The files of one sample, already downloaded and untarred.
    type Item = TarballSample;

    fn new(options: Self::Config, context: &CachedSourceContext<'_>) -> Result<Self, String> {
        check_partition(options.source.rank, options.source.world_size)?;
        // Shard keys are complete URLs. Changing the bearer token starts a fresh cache.
        let cache = options.cache(
            context.job_cache,
            Some(&format!("wds:{}", options.source.auth_token)),
        )?;
        let mut config = options.source;
        if config.concurrent_downloads == 0 {
            info!("WDS: Defaulting to {DEFAULT_CONCURRENT_DOWNLOADS} concurrent_downloads");
            config.concurrent_downloads = DEFAULT_CONCURRENT_DOWNLOADS;
        }
        Ok(Self {
            cache,
            config,
            http: Arc::new(new_shared_client(context.settings.max_connections)),
            image_transform: context.settings.image_transform.clone(),
            encoding: context.settings.encoding,
            retries: max_retries_from_env(),
            pass: context.settings.pass,
        })
    }

    /// List the shards, then download and untar several of them at once.
    async fn enumerate(&self, items: kanal::Sender<Self::Item>) -> Result<(), String> {
        tasks_from_shards(
            self.http.clone(),
            self.cache.clone(),
            items,
            &self.config,
            self.retries,
            self.pass,
        )
        .await
    }

    fn enumeration_threads(&self) -> usize {
        // Untarring is CPU work: one thread per concurrent download.
        self.config.concurrent_downloads.max(4)
    }

    async fn load(&self, item: Self::Item) -> Result<Sample, LoadError> {
        worker_wds::process_sample(
            item,
            self.image_transform.clone(),
            self.encoding,
            self.config.reference_image_type.clone(),
        )
        .await
        .map_err(|()| LoadError::Skip)
    }

    fn max_tasks(&self) -> usize {
        let cpus = num_cpus::get();
        max_tasks_from_env(cpus).min(cpus * 4)
    }

    fn queue_capacity(&self, samples_buffer: usize) -> usize {
        // Leave room for bursts from each shard even with a small output buffer.
        (samples_buffer * 2).max(self.config.concurrent_downloads * PREFETCH_ITEMS_PER_DOWNLOAD)
    }
}

// -------- Unit tests --------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::DatagoClient;
    use crate::error::DatagoError;
    use serde_json::json;
    use std::collections::HashSet;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const SAMPLE_COUNT: usize = 16;
    const READ_TIMEOUT: Duration = Duration::from_secs(5);

    #[test]
    fn item_queue_scales_with_configured_downloads_and_output_buffer() {
        let context = CachedSourceContext {
            settings: &crate::source::SourceContext {
                image_transform: Arc::new(None),
                pyramidal_rescale: None,
                encoding: ImageEncoding::default(),
                max_connections: 16,
                pass: 0,
            },
            job_cache: &Default::default(),
        };
        for (downloads, expected_capacity) in [(0, 128), (1, 16), (16, 256)] {
            let config = serde_json::from_value(json!({
                "url": "http://localhost/listing",
                "concurrent_downloads": downloads,
            }))
            .unwrap();
            let source = WebDatasetSource::new(config, &context).unwrap();
            assert_eq!(source.queue_capacity(1), expected_capacity);
            assert_eq!(source.queue_capacity(256), 512);
        }
    }

    fn shard(start: usize, end: usize) -> Vec<u8> {
        let mut jpeg = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(4, 3, image::Rgb([11, 22, 33]))
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        let mut archive = tar::Builder::new(Vec::new());
        for id in start..end {
            for (extension, bytes) in [("jpg", jpeg.get_ref().as_slice()), ("cls", b"1".as_slice())]
            {
                let mut header = tar::Header::new_gnu();
                header.set_size(bytes.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                archive
                    .append_data(&mut header, format!("{id:04}.{extension}"), bytes)
                    .unwrap();
            }
        }
        archive.into_inner().unwrap()
    }

    #[tokio::test]
    async fn reads_pax_path_split_across_body_chunks() {
        let mut archive = tar::Builder::new(Vec::new());
        archive
            .append_pax_extensions([("path", b"sample.txt".as_slice())])
            .unwrap();
        let payload = b"caption";
        let mut header = tar::Header::new_ustar();
        header.set_size(payload.len() as u64);
        archive
            .append_data(&mut header, "fallback.txt", payload.as_slice())
            .unwrap();
        let bytes = archive.into_inner().unwrap();

        // The PAX record starts after the 512-byte header. Make the reader
        // wait for more bytes twice while it is reading that same record.
        let chunks = [&bytes[..516], &bytes[516..520], &bytes[520..]];
        let stream = futures::stream::iter(chunks).then(|chunk| async move {
            tokio::task::yield_now().await;
            Ok::<_, std::io::Error>(chunk)
        });
        let reader = StreamReader::new(Box::pin(stream)).compat();
        let config = serde_json::from_value(json!({"url": "fixture.tar"})).unwrap();
        let (sender, receiver) = kanal::unbounded_async();
        let mut output = ShardOutput {
            sender: &sender,
            published: 0,
            skip: 0,
        };
        assert!(read_shard(reader, "fixture.tar", &config, &mut output)
            .await
            .unwrap());
        assert_eq!(output.published, 1);
        let sample = receiver.recv().await.unwrap();
        assert_eq!(sample.content.len(), 1);
        assert_eq!(sample.content[0].filename, "sample.txt");
        assert_eq!(sample.content[0].buffer, payload);
    }

    async fn fixture(fail_second_shard: bool) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/listing"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "items": [
                    {"mediaLink": format!("{}/first.tar", server.uri())},
                    {"mediaLink": format!("{}/second.tar", server.uri())},
                ]
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/first.tar"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(shard(0, SAMPLE_COUNT / 2)))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/second.tar"))
            .respond_with(if fail_second_shard {
                ResponseTemplate::new(404)
            } else {
                ResponseTemplate::new(200).set_body_bytes(shard(SAMPLE_COUNT / 2, SAMPLE_COUNT))
            })
            .mount(&server)
            .await;
        server
    }

    fn client(url: String, random_sampling: bool, rank: usize, world_size: usize) -> DatagoClient {
        DatagoClient::new(
            json!({
                "source_type": "webdataset",
                "source_config": {
                    "url": url, "random_sampling": random_sampling,
                    "concurrent_downloads": 2, "rank": rank, "world_size": world_size,
                },
                // Consume the finite fixture through EOS, not an early-limit exit.
                "limit": SAMPLE_COUNT * 2, "samples_buffer_size": 1,
            })
            .to_string(),
        )
    }

    fn collect(client: &DatagoClient) -> Vec<Sample> {
        let mut samples = Vec::new();
        while let Some(sample) = client
            .try_get_sample_timeout(READ_TIMEOUT)
            .expect("WebDataset fixture pipeline failed")
        {
            let payload = sample.image.get_payload();
            assert_eq!(
                (
                    payload.width,
                    payload.height,
                    payload.channels,
                    payload.bit_depth
                ),
                (4, 3, 3, 8)
            );
            assert!(!payload.data.is_empty());
            samples.push(sample);
            assert!(
                samples.len() <= SAMPLE_COUNT,
                "fixture delivered duplicate samples"
            );
        }
        samples
    }

    fn ids(samples: &[Sample]) -> HashSet<String> {
        let ids: HashSet<_> = samples.iter().map(|sample| sample.id.clone()).collect();
        assert_eq!(ids.len(), samples.len(), "duplicate sample IDs");
        ids
    }

    // WebDataset keys run up to the first "." of the file name, so "0000.seg.png"
    // belongs to sample "0000", next to "0000.jpg".
    fn compound_extension_shard() -> Vec<u8> {
        let encode = |format| {
            let mut bytes = Cursor::new(Vec::new());
            image::RgbImage::from_pixel(4, 3, image::Rgb([11, 22, 33]))
                .write_to(&mut bytes, format)
                .unwrap();
            bytes.into_inner()
        };
        let (jpg, png) = (
            encode(image::ImageFormat::Jpeg),
            encode(image::ImageFormat::Png),
        );
        let mut archive = tar::Builder::new(Vec::new());
        for (filename, bytes) in [
            ("0000.jpg", jpg.as_slice()),
            ("0000.seg.png", png.as_slice()),
            ("0001.jpg", jpg.as_slice()),
            ("0001.cls", b"1".as_slice()),
            ("0001.depth.png", png.as_slice()),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            archive.append_data(&mut header, filename, bytes).unwrap();
        }
        archive.into_inner().unwrap()
    }

    async fn compound_extension_fixture() -> MockServer {
        shard_fixture(compound_extension_shard()).await
    }

    async fn shard_fixture(bytes: Vec<u8>) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/listing"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "items": [{"mediaLink": format!("{}/compound.tar", server.uri())}]
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/compound.tar"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes))
            .mount(&server)
            .await;
        server
    }

    #[test]
    fn webdataset_keys_preserve_directories() {
        assert_eq!(key_and_field("0000.jpg"), Some(("0000", "jpg")));
        assert_eq!(
            key_and_field("dir.v1/nested/0000.seg.png"),
            Some(("dir.v1/nested/0000", "seg.png"))
        );
        assert_eq!(key_and_field("dir.v1/no_extension"), None);
        assert_eq!(key_and_field("dir/.hidden.jpg"), None);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn directory_samples_keep_distinct_ids_fields_and_ranks() {
        let mut png = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(4, 3, image::Rgb([11, 22, 33]))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let keys = ["a.v1/0000", "b/0000"];
        let mut archive = tar::Builder::new(Vec::new());
        for key in keys {
            // Put the auxiliary image first to verify exact reference selection.
            for (field, bytes) in [
                ("seg.png", png.get_ref().as_slice()),
                ("png", png.get_ref().as_slice()),
                ("json", b"base".as_slice()),
                ("caption.json", b"caption".as_slice()),
                ("metadata.json", b"metadata".as_slice()),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_size(bytes.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                archive
                    .append_data(&mut header, format!("{key}.{field}"), bytes)
                    .unwrap();
            }
        }
        let server = shard_fixture(archive.into_inner().unwrap()).await;
        for world_size in [1, 3] {
            let mut delivered = HashSet::new();
            for rank in 0..world_size {
                let client = DatagoClient::new(
                    json!({
                        "source_type": "webdataset",
                        "source_config": {
                            "url": format!("{}/listing", server.uri()),
                            "reference_image_type": "png",
                            "concurrent_downloads": 1, "rank": rank, "world_size": world_size,
                        },
                        "limit": 10, "samples_buffer_size": 1,
                    })
                    .to_string(),
                );
                let samples = collect(&client);
                let expected: HashSet<_> = keys
                    .iter()
                    .filter(|key| hash_fn(key) % world_size as u64 == rank as u64)
                    .map(|key| key.to_string())
                    .collect();
                assert_eq!(ids(&samples), expected);
                for sample in samples {
                    assert!(delivered.insert(sample.id.clone()));
                    assert_eq!(sample.additional_images.len(), 1);
                    assert!(sample
                        .additional_images
                        .contains_key(&format!("{}.seg.png", sample.id)));
                    assert_eq!(sample.attributes.len(), 3);
                    assert_eq!(sample.attributes["json"], "base");
                    assert_eq!(sample.attributes["caption.json"], "caption");
                    assert_eq!(sample.attributes["metadata.json"], "metadata");
                }
            }
            assert_eq!(delivered, keys.map(String::from).into_iter().collect());
        }
    }

    #[test]
    fn test_urls_from_pattern() {
        let urls = explode("https://example.com/train-{000000..000009}.tar").unwrap();
        assert_eq!(urls.len(), 10);
        assert_eq!(urls[0], "https://example.com/train-000000.tar");
        assert_eq!(urls[9], "https://example.com/train-000009.tar");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_webdataset_dispatch() {
        let server = fixture(false).await;
        for random_sampling in [false, true] {
            let config = SourceWebDatasetConfig {
                url: format!("{}/listing", server.uri()),
                reference_image_type: "jpg".into(),
                random_sampling,
                seed: None,
                concurrent_downloads: 2,
                rank: 0,
                world_size: 1,
                auth_token: String::new(),
            };
            let http = Arc::new(new_shared_client(2));
            let (sender, receiver) = kanal::bounded(2);
            let feeder =
                tokio::spawn(
                    async move { tasks_from_shards(http, None, sender, &config, 1, 0).await },
                );
            let received = (0..SAMPLE_COUNT)
                .map(|_| receiver.recv_timeout(READ_TIMEOUT))
                .collect::<Result<Vec<_>, _>>();
            let end = received
                .as_ref()
                .ok()
                .map(|_| receiver.recv_timeout(READ_TIMEOUT));
            // Always shut down and join before asserting, including on failure.
            receiver.close().unwrap();
            feeder.await.unwrap().expect("fixture feeder failed");
            // The feeder returning drops the last sender, which closes the
            // queue: there is no marker item, and no wait for the timeout.
            use kanal::ReceiveErrorTimeout::{Closed, SendClosed};
            assert!(matches!(
                end.expect("fixture metadata read failed"),
                Err(Closed | SendClosed)
            ));
            for sample in received.expect("fixture feeder did not deliver metadata") {
                assert_eq!(sample.content.len(), 2);
                assert!(sample.iter().all(|file| !file.buffer.is_empty()));
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_webdataset_orchestrate() {
        let server = fixture(false).await;
        let expected: HashSet<_> = (0..SAMPLE_COUNT).map(|id| format!("{id:04}")).collect();
        for random_sampling in [false, true] {
            for _ in 0..2 {
                let client = client(format!("{}/listing", server.uri()), random_sampling, 0, 1);
                let samples = collect(&client);
                assert_eq!(ids(&samples), expected);
            }
        }
        // Random sampling and concurrent decoding need not produce different
        // orders on every run. The contract is complete, unique delivery.
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_webdataset_ranks() {
        let server = fixture(false).await;
        let mut all_ids = HashSet::new();
        for rank in 0..2 {
            let client = client(format!("{}/listing", server.uri()), false, rank, 2);
            let samples = collect(&client);
            let actual = ids(&samples);
            let expected: HashSet<_> = (0..SAMPLE_COUNT)
                .map(|id| format!("{id:04}"))
                .filter(|id| hash_fn(id) % 2 == rank as u64)
                .collect();
            assert_eq!(actual, expected);
            assert!(all_ids.is_disjoint(&actual));
            all_ids.extend(actual);
        }
        assert_eq!(all_ids.len(), SAMPLE_COUNT);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn failed_shard_is_reported_as_source_failure_not_exhaustion() {
        let server = fixture(true).await;
        let client = client(format!("{}/listing", server.uri()), false, 0, 1);
        loop {
            match client.try_get_sample_timeout(READ_TIMEOUT) {
                Ok(Some(_)) => {} // A successful shard may publish first.
                Err(DatagoError::Source(message)) => {
                    assert!(
                        message.contains("404"),
                        "missing HTTP failure context: {message}"
                    );
                    break;
                }
                other => panic!("expected a shard failure, got {other:?}"),
            }
        }
        assert!(client.try_get_sample().unwrap().is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn retries_truncated_shards_without_replaying_queued_samples() {
        let full = shard(0, 4);
        let truncated = |entry_index| {
            let offset = tar::Archive::new(full.as_slice())
                .entries()
                .unwrap()
                .nth(entry_index)
                .unwrap()
                .unwrap()
                .raw_file_position() as usize;
            full[..offset + 8].to_vec() // Cut off the JPEG's payload.
        };
        // The first two attempts each queue a longer prefix before failing.
        let responses = [truncated(2), truncated(6), full];
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/listing"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "items": [{"mediaLink": format!("{}/shard.tar", server.uri())}]
            })))
            .expect(2)
            .mount(&server)
            .await;
        let attempts = AtomicUsize::new(0);
        Mock::given(method("GET"))
            .and(path("/shard.tar"))
            .respond_with(move |_: &wiremock::Request| {
                let attempt = attempts.fetch_add(1, Ordering::Relaxed);
                ResponseTemplate::new(200).set_body_bytes(responses[attempt].clone())
            })
            .expect(3)
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mut client = client(format!("{}/listing", server.uri()), false, 0, 1);
        client.source_config["cache_dir"] = json!(dir.path());
        client.source_config["cache_max_bytes"] = json!(1 << 20);
        let expected = (0..4).map(|id| format!("{id:04}")).collect();
        assert_eq!(ids(&collect(&client)), expected);
        client.start();
        assert_eq!(ids(&collect(&client)), expected);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn compound_extensions_stay_in_their_sample() {
        let server = compound_extension_fixture().await;
        let config = SourceWebDatasetConfig {
            url: format!("{}/listing", server.uri()),
            reference_image_type: "jpg".into(),
            random_sampling: false,
            seed: None,
            concurrent_downloads: 1,
            rank: 0,
            world_size: 1,
            auth_token: String::new(),
        };
        let (sender, receiver) = kanal::bounded(8);
        pull_tarballs_task(
            Arc::new(new_shared_client(1)),
            None,
            json!(format!("{}/compound.tar", server.uri())),
            1,
            sender.clone(),
            config,
        )
        .await
        .unwrap();

        let mut groups = Vec::new();
        while let Some(sample) = receiver.try_recv().unwrap() {
            let mut filenames: Vec<_> = sample.iter().map(|file| file.filename.clone()).collect();
            filenames.sort();
            groups.push(filenames);
        }
        assert_eq!(
            groups,
            [
                vec!["0000.jpg", "0000.seg.png"],
                vec!["0001.cls", "0001.depth.png", "0001.jpg"],
            ]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn compound_extension_images_reach_additional_images() {
        let server = compound_extension_fixture().await;
        let client = client(format!("{}/listing", server.uri()), false, 0, 1);
        let mut additional: Vec<_> = collect(&client)
            .iter()
            .map(|sample| {
                let mut filenames: Vec<_> = sample.additional_images.keys().cloned().collect();
                filenames.sort();
                (sample.id.clone(), filenames)
            })
            .collect();
        additional.sort();
        assert_eq!(
            additional,
            [
                ("0000".to_string(), vec!["0000.seg.png".to_string()]),
                ("0001".to_string(), vec!["0001.depth.png".to_string()]),
            ]
        );
    }

    #[test]
    #[ignore = "opt-in smoke test against the external GCS dataset"]
    fn public_bucket_smoke() {
        for random_sampling in [false, true] {
            let client = client(
                "https://storage.googleapis.com/storage/v1/b/webdataset/o?prefix=fake-imagenet/"
                    .into(),
                random_sampling,
                0,
                1,
            );
            for _ in 0..2 {
                assert!(client
                    .try_get_sample_timeout(Duration::from_secs(30))
                    .expect("public GCS pipeline failed")
                    .is_some());
            }
            client.stop();
        }
    }
}
