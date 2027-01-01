use crate::error::DatagoError;
use crate::generator_files::FileSource;
use crate::generator_http::DbSource;
use crate::generator_wds::WebDatasetSource;
use crate::image_processing::{ARAwareTransform, ImageEncoding, PyramidalRescaleConfig};
use crate::pipeline::PipelineControl;
use crate::source::{self, Source, SourceContext};
use crate::structs::{DatagoClientConfig, ImageFormat, Sample, SourceType};

use crate::structs::sample_to_python_types;
use crate::structs::DatagoEngine;
use log::{error, warn};
use pyo3::prelude::*;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);
const SIGNAL_INTERVAL: Duration = Duration::from_millis(100);
const STOP_GRACE_PERIOD: Duration = Duration::from_millis(100);

/// Number of background cleanup threads waiting for or joining native workers.
/// Blocking-pool tasks which outlive runtime shutdown are not counted here.
static LIVE_CLEANUP_THREADS: AtomicUsize = AtomicUsize::new(0);

enum ReceiveFailure<E> {
    Timeout,
    Closed,
    Interrupted(E),
}

/// Mutable engine state, kept behind a mutex so Python callers never touch PyO3's
/// per-object borrow flag. `stop()` can therefore always make progress while a
/// reader is waiting, and concurrent calls serialize instead of raising
/// `RuntimeError: Already borrowed`.
struct ClientState {
    lifecycle: ClientLifecycle,
    generation: u64,
}

struct SampleReader {
    samples_rx: kanal::Receiver<Option<Sample>>,
    generation: u64,
    control: PipelineControl,
}

enum ClientLifecycle {
    Idle,
    Running(DatagoEngine),
    Stopped,
}

#[pyclass(frozen)]
pub struct DatagoClient {
    source_type: SourceType,
    pub source_config: serde_json::Value,
    pub samples_buffer: usize,
    pub limit: usize,

    // Perf settings
    pub max_connections: usize,

    // Sample processing
    pub image_transform: Option<ARAwareTransform>,
    pub pyramidal_rescale: Option<PyramidalRescaleConfig>,
    pub encode_images: bool,
    pub img_to_rgb8: bool,
    pub encode_format: crate::image_processing::EncodeFormat,
    pub jpeg_quality: u8,
    pub image_format: ImageFormat,

    owner_pid: AtomicU32,
    runtime: Option<ClientRuntime>,

    config_error: Option<String>,
}

struct ClientRuntime {
    job_cache: crate::disk_cache::JobCache,
    state: Mutex<ClientState>,
}

impl Default for ClientRuntime {
    fn default() -> Self {
        Self {
            job_cache: Default::default(),
            state: Mutex::new(ClientState {
                lifecycle: ClientLifecycle::Idle,
                generation: 0,
            }),
        }
    }
}

/// Number of cleanup threads waiting for or joining native workers, including
/// the drop grace period. Counts reaper threads, not every native thread:
/// blocking-pool tasks may outlive their runtime's shutdown timeout and are not
/// included once the engine's feeder and worker threads have been joined.
#[pyfunction]
pub fn live_cleanup_threads() -> usize {
    LIVE_CLEANUP_THREADS.load(Ordering::SeqCst)
}

#[pymethods]
impl DatagoClient {
    #[new]
    pub fn new(str_config: String) -> Self {
        match DatagoClientConfig::parse(&str_config) {
            Ok(config) => {
                let mut image_transform: Option<ARAwareTransform> = None;
                let mut pyramidal_rescale: Option<PyramidalRescaleConfig> = None;
                let mut encode_images = false;
                let mut img_to_rgb8 = false;
                let mut encode_format = crate::image_processing::EncodeFormat::default();
                let mut jpeg_quality = 92u8;

                if let Some(image_config) = config.image_config {
                    if image_config.crop_and_resize {
                        image_transform = Some(image_config.get_ar_aware_transform());
                    }
                    pyramidal_rescale = image_config.pyramidal_rescale;
                    encode_images = image_config.pre_encode_images;
                    img_to_rgb8 = image_config.image_to_rgb8;
                    encode_format = image_config.encode_format;
                    jpeg_quality = image_config.jpeg_quality;
                }

                DatagoClient {
                    source_type: config.source_type,
                    source_config: config.source_config,
                    samples_buffer: config.samples_buffer_size,
                    limit: config.limit,
                    max_connections: 128,
                    image_transform,
                    pyramidal_rescale,
                    encode_images,
                    img_to_rgb8,
                    encode_format,
                    jpeg_quality,
                    image_format: config.image_format,
                    owner_pid: AtomicU32::new(0),
                    runtime: Some(ClientRuntime::default()),
                    config_error: None,
                }
            }
            Err(error) => DatagoClient {
                source_type: SourceType::Invalid,
                source_config: serde_json::Value::Null,
                samples_buffer: 0,
                limit: 0,
                max_connections: 0,
                image_transform: None,
                pyramidal_rescale: None,
                encode_images: false,
                img_to_rgb8: false,
                encode_format: crate::image_processing::EncodeFormat::default(),
                jpeg_quality: 92,
                image_format: ImageFormat::default(),
                owner_pid: AtomicU32::new(0),
                runtime: Some(ClientRuntime::default()),
                config_error: Some(error),
            },
        }
    }

    /// Start streaming. Safe to call again after the stream ends or after `stop()`.
    /// Raise `ValueError` if the client or source configuration is invalid.
    #[pyo3(name = "start")]
    fn py_start(&self) -> PyResult<()> {
        self.start_result().map_err(Into::into)
    }

    /// Return the next sample, or `None` once the stream is exhausted or stopped.
    /// Reads do not silently restart: call `start()` again for a new pass.
    /// Raise `RuntimeError` on a fatal source/worker failure, `ValueError` on
    /// invalid configuration/arguments, or `TimeoutError` if this read times out.
    /// A timeout leaves the pass running; retry the read or call `stop()`.
    #[pyo3(name = "get_sample", signature = (*, timeout=None))]
    fn py_get_sample(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<Option<Sample>> {
        self.get_sample_python(py, python_timeout(timeout)?)
    }

    /// Return the next sample using native Python types, with the same semantics
    /// as `get_sample()`.
    #[pyo3(name = "get_sample_auto_convert", signature = (*, timeout=None))]
    fn py_get_sample_auto_convert(
        &self,
        py: Python<'_>,
        timeout: Option<f64>,
    ) -> PyResult<Option<Py<PyAny>>> {
        self.get_sample_auto_convert(py, python_timeout(timeout)?)
    }

    /// Stop streaming and release the worker threads.
    #[pyo3(name = "stop")]
    fn py_stop(&self, py: Python<'_>) {
        self.stop_python(py);
    }
}

impl DatagoClient {
    // A fork copies native locks and channels but leaves their worker threads in the parent.
    fn check_process(&self) -> Result<(), DatagoError> {
        let pid = std::process::id();
        match self.owner_pid.load(Ordering::Relaxed) {
            0 => {
                self.owner_pid.store(pid, Ordering::Relaxed);
                Ok(())
            }
            owner if owner == pid => Ok(()),
            _ => Err(DatagoError::Worker(
                "DatagoClient was used before fork; start a separate client in each worker".into(),
            )),
        }
    }

    fn state(&self) -> MutexGuard<'_, ClientState> {
        self.runtime
            .as_ref()
            .unwrap()
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Explicit start permits an intentional restart after stop/EOS.
    pub fn start(&self) {
        if let Err(error) = self.start_result() {
            error!("{error}");
        }
    }

    fn start_result(&self) -> Result<(), DatagoError> {
        self.check_process()?;
        self.start_locked(&mut self.state())
    }

    fn start_locked(&self, state: &mut ClientState) -> Result<(), DatagoError> {
        if matches!(state.lifecycle, ClientLifecycle::Running(_)) {
            return Ok(());
        }
        if let Some(error) = &self.config_error {
            return Err(DatagoError::Configuration(error.clone()));
        }
        let context = SourceContext {
            image_transform: Arc::new(self.image_transform.clone()),
            pyramidal_rescale: self.pyramidal_rescale,
            encoding: ImageEncoding {
                encode_images: self.encode_images,
                img_to_rgb8: self.img_to_rgb8,
                encode_format: self.encode_format,
                jpeg_quality: self.jpeg_quality,
            },
            max_connections: self.max_connections,
            pass: state.generation,
        };
        let job_cache = &self.runtime.as_ref().unwrap().job_cache;
        let cached = crate::source::CachedSourceContext {
            settings: &context,
            job_cache,
        };
        let engine = match self.source_type {
            SourceType::Zarr => self.launch::<crate::generator_zarr::ZarrSource, _>(&cached),
            SourceType::File => source::launch::<FileSource>(
                &self.source_config,
                &context,
                self.samples_buffer,
                self.limit,
            ),
            SourceType::Db => self.launch::<DbSource, _>(&cached),
            SourceType::WebDataset => self.launch::<WebDatasetSource, _>(&cached),
            SourceType::Invalid => Err(DatagoError::Configuration("invalid source type".into())),
        }?;
        state.generation = state.generation.wrapping_add(1);
        state.lifecycle = ClientLifecycle::Running(engine);
        Ok(())
    }

    /// Start one pass over source `S` with this client's settings.
    fn launch<S: Source<C>, C>(&self, context: &C) -> Result<DatagoEngine, DatagoError> {
        source::launch_with_context::<S, _>(
            &self.source_config,
            context,
            self.samples_buffer,
            self.limit,
        )
    }

    /// Snapshot one engine generation; stale readers cannot stop a newer pass.
    fn sample_receiver(&self) -> Result<Option<SampleReader>, DatagoError> {
        self.check_process()?;
        let mut state = self.state();
        if matches!(state.lifecycle, ClientLifecycle::Stopped) {
            return Ok(None);
        }
        if matches!(state.lifecycle, ClientLifecycle::Idle) {
            self.start_locked(&mut state)?;
        }
        Ok(match &state.lifecycle {
            ClientLifecycle::Running(engine) => Some(SampleReader {
                samples_rx: engine.samples_rx.clone(),
                generation: state.generation,
                control: engine.control.clone(),
            }),
            _ => None,
        })
    }

    fn take_engine(&self) -> Option<DatagoEngine> {
        self.take_engine_if(None)
    }

    fn take_engine_for(&self, generation: u64) -> Option<DatagoEngine> {
        self.take_engine_if(Some(generation))
    }

    /// Take ownership of the running engine (only if the optional generation
    /// still matches) and close both pipeline queues so producers observe the
    /// cancellation.
    fn take_engine_if(&self, generation: Option<u64>) -> Option<DatagoEngine> {
        self.check_process().ok()?;
        let mut state = self.state();
        if let Some(generation) = generation {
            if state.generation != generation {
                return None;
            }
        }
        let engine = match std::mem::replace(&mut state.lifecycle, ClientLifecycle::Stopped) {
            ClientLifecycle::Running(engine) => Some(engine),
            ClientLifecycle::Idle | ClientLifecycle::Stopped => None,
        };
        if let Some(engine) = &engine {
            engine.close();
        }
        engine
    }

    /// Compatibility read. Logs fatal errors and returns `None` on failure.
    /// Prefer [`try_get_sample`](Self::try_get_sample) to distinguish failure from
    /// exhaustion. Reads after exhaustion or stop do not restart the engine.
    pub fn get_sample(&self) -> Option<Sample> {
        match self.try_get_sample() {
            Ok(sample) => sample,
            Err(error) => {
                error!("{error}");
                None
            }
        }
    }

    /// Return a sample, clean exhaustion/explicit stop, or a read/pipeline error.
    /// Unreadable individual samples remain skippable. Fatal failure ends this
    /// pass; call [`start`](Self::start) to explicitly begin another.
    pub fn try_get_sample(&self) -> Result<Option<Sample>, DatagoError> {
        self.try_get_sample_timeout(TIMEOUT)
    }

    /// As [`try_get_sample`](Self::try_get_sample), with a per-read timeout.
    /// A timeout leaves the pass running, including at the default 300s deadline.
    /// Retry the read to continue, or call [`stop`](Self::stop) to cancel the pass.
    pub fn try_get_sample_timeout(&self, timeout: Duration) -> Result<Option<Sample>, DatagoError> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| DatagoError::Configuration("timeout is too large".into()))?;
        let Some(reader) = self.sample_receiver()? else {
            return Ok(None);
        };
        let result =
            receive_until::<std::convert::Infallible>(&reader.samples_rx, deadline, |timeout| {
                reader
                    .samples_rx
                    .recv_timeout(timeout)
                    .map_err(|error| match error {
                        kanal::ReceiveErrorTimeout::Timeout => ReceiveFailure::Timeout,
                        _ => ReceiveFailure::Closed,
                    })
            });
        if reader.control.error().is_none() {
            if let Ok(Some(sample)) = result {
                return Ok(Some(sample));
            }
            if matches!(result, Err(ReceiveFailure::Timeout)) {
                return Err(DatagoError::Timeout);
            }
        }
        let engine = self.take_engine_for(reader.generation);
        if let Some(engine) = engine {
            finish_engine(engine);
        }
        if let Some(error) = reader.control.error() {
            return Err(error);
        }
        match result {
            Err(ReceiveFailure::Interrupted(never)) => match never {},
            _ => Ok(None),
        }
    }

    fn get_sample_auto_convert(
        &self,
        py: Python<'_>,
        timeout: Duration,
    ) -> PyResult<Option<Py<PyAny>>> {
        let sample = match self.get_sample_python(py, timeout)? {
            Some(sample) => sample,
            None => return Ok(None),
        };
        sample_to_python_types(sample, py, self.image_format).map(Some)
    }

    /// Blocking stop: closes both pipeline queues and joins the worker threads.
    /// The Python binding uses a short grace period plus a background reaper
    /// instead, so it never blocks object teardown on stalled native IO.
    pub fn stop(&self) {
        if let Some(engine) = self.take_engine() {
            join_engine(engine);
        }
    }

    fn get_sample_python(&self, py: Python<'_>, timeout: Duration) -> PyResult<Option<Sample>> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("timeout is too large"))?;
        let Some(reader) = self.sample_receiver()? else {
            return Ok(None);
        };
        let result = receive_until::<PyErr>(&reader.samples_rx, deadline, |timeout| {
            py.check_signals().map_err(ReceiveFailure::Interrupted)?;
            py.detach(|| reader.samples_rx.recv_timeout(timeout))
                .map_err(|error| match error {
                    kanal::ReceiveErrorTimeout::Timeout => ReceiveFailure::Timeout,
                    _ => ReceiveFailure::Closed,
                })
        });
        if reader.control.error().is_none() {
            if let Ok(Some(sample)) = result {
                return Ok(Some(sample));
            }
            if matches!(result, Err(ReceiveFailure::Timeout)) {
                return Err(DatagoError::Timeout.into());
            }
        }
        let engine = self.take_engine_for(reader.generation);
        if let Some(engine) = engine {
            wait_or_reap_engine(py, engine);
        }
        // Preserve Python interrupts even if a producer failed concurrently.
        if let Err(ReceiveFailure::Interrupted(error)) = result {
            return Err(error);
        }
        if let Some(error) = reader.control.error() {
            return Err(error.into());
        }
        Ok(None)
    }

    fn stop_python(&self, py: Python<'_>) {
        if let Some(engine) = self.take_engine() {
            wait_or_reap_engine(py, engine);
        }
    }
}

fn receive_until<E>(
    samples_rx: &kanal::Receiver<Option<Sample>>,
    deadline: Instant,
    mut wait: impl FnMut(Duration) -> Result<Option<Sample>, ReceiveFailure<E>>,
) -> Result<Option<Sample>, ReceiveFailure<E>> {
    loop {
        match samples_rx.try_recv() {
            Ok(Some(Some(sample))) => return Ok(Some(sample)),
            Ok(None) => {}
            Ok(Some(None)) | Err(_) => return Ok(None),
        }

        let remaining = deadline.saturating_duration_since(Instant::now());
        match wait(remaining.min(SIGNAL_INTERVAL)) {
            Ok(Some(sample)) => return Ok(Some(sample)),
            Ok(None) => return Ok(None),
            Err(ReceiveFailure::Timeout) if Instant::now() < deadline => continue,
            Err(ReceiveFailure::Timeout) => {
                return Err(ReceiveFailure::Timeout);
            }
            Err(error) => return Err(error),
        }
    }
}

/// Wait up to a short grace period for the engine to wind down, then hand the
/// join off to a background cleanup thread. The GIL is released while polling
/// and joining so other Python threads keep running.
fn wait_or_reap_engine(py: Python<'_>, engine: DatagoEngine) {
    py.detach(move || {
        finish_engine(engine);
    });
}

fn python_timeout(timeout: Option<f64>) -> PyResult<Duration> {
    match timeout {
        None => Ok(TIMEOUT),
        Some(seconds) => Duration::try_from_secs_f64(seconds).map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("timeout must be finite and nonnegative")
        }),
    }
}

fn finish_engine(engine: DatagoEngine) {
    if wait_for_engine(&engine, STOP_GRACE_PERIOD) {
        join_engine(engine);
    } else {
        reap_engine(engine, Duration::ZERO);
    }
}

fn wait_for_engine(engine: &DatagoEngine, grace_period: Duration) -> bool {
    wait_until_finished(grace_period, || engine_finished(engine))
}

fn wait_until_finished(grace_period: Duration, finished: impl Fn() -> bool) -> bool {
    let deadline = Instant::now() + grace_period;
    while !finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    finished()
}

fn join_engine(mut engine: DatagoEngine) {
    join_threads([engine.feeder.take(), engine.worker.take()]);
}

fn join_threads(threads: [Option<std::thread::JoinHandle<()>>; 2]) {
    for handle in threads.into_iter().flatten() {
        if let Err(error) = handle.join() {
            error!("Failed to join datago thread: {:?}", error);
        }
    }
}

/// Join a still-running engine on a detached thread. This is the escape hatch
/// for blocking IO that cannot be cancelled. Drop delegates its grace period
/// here so it never sleeps while holding the GIL or calls into Python during
/// interpreter shutdown.
fn reap_engine(mut engine: DatagoEngine, grace_period: Duration) {
    reap_engine_threads([engine.feeder.take(), engine.worker.take()], grace_period);
}

pub(crate) fn reap_engine_threads(
    threads: [Option<std::thread::JoinHandle<()>>; 2],
    grace_period: Duration,
) {
    LIVE_CLEANUP_THREADS.fetch_add(1, Ordering::SeqCst);
    let spawned = std::thread::Builder::new()
        .name("datago-cleanup".to_string())
        .spawn(move || {
            if !wait_until_finished(grace_period, || {
                threads
                    .iter()
                    .flatten()
                    .all(std::thread::JoinHandle::is_finished)
            }) {
                warn!(
                    "datago: native workers still busy after the stop grace period; joining them \
                     on a background cleanup thread (live cleanup threads: {})",
                    LIVE_CLEANUP_THREADS.load(Ordering::SeqCst)
                );
            }
            join_threads(threads);
            LIVE_CLEANUP_THREADS.fetch_sub(1, Ordering::SeqCst);
        });
    if let Err(error) = spawned {
        // If the OS refuses another thread, dropping JoinHandles detaches them;
        // do not block Python object destruction as a fallback.
        LIVE_CLEANUP_THREADS.fetch_sub(1, Ordering::SeqCst);
        error!("Failed to start datago cleanup reaper: {error}");
    }
}

fn engine_finished(engine: &DatagoEngine) -> bool {
    let feeder_finished = match &engine.feeder {
        Some(thread) => thread.is_finished(),
        None => true,
    };
    let worker_finished = match &engine.worker {
        Some(thread) => thread.is_finished(),
        None => true,
    };
    feeder_finished && worker_finished
}

// Ensure cleanup happens even if stop() wasn't called
impl Drop for DatagoClient {
    fn drop(&mut self) {
        if self.check_process().is_err() {
            // Destructors may acquire locks held by threads that vanished at fork.
            std::mem::forget(self.runtime.take());
            return;
        }
        // PyO3 may destroy the object while holding the GIL. Cancel immediately
        // and let an owned reaper join workers without blocking object teardown.
        if let Some(engine) = self.take_engine() {
            if engine_finished(&engine) {
                join_engine(engine);
            } else {
                reap_engine(engine, STOP_GRACE_PERIOD);
            }
        }
    }
}

#[pyfunction(signature = (log_level=None))]
pub fn initialize_logging(log_level: Option<String>) -> bool {
    // Try to initialize logging, return false if it fails, e.g. if this function is called multiple times.
    if let Some(level) = log_level {
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(level))
            .try_init()
            .is_ok()
    } else {
        env_logger::try_init().is_ok()
    }
}

// -------- Unit tests --------

mod tests {
    #[cfg(test)]
    use crate::client::{ClientLifecycle, DatagoClient};

    #[cfg(test)]
    use crate::pipeline::PipelineControl;
    #[cfg(test)]
    use crate::structs::DatagoEngine;

    #[cfg(test)]
    use std::collections::HashSet;

    #[cfg(test)]
    use serde_json::json;

    #[cfg(test)]
    use crate::image_processing::ImageTransformConfig;

    #[cfg(test)]
    use crate::structs::PythonImagePayload;

    #[test]
    fn drop_does_not_wait_for_busy_workers() {
        let client = DatagoClient::new("{}".to_string());
        let (_samples_tx, samples_rx) = kanal::bounded(1);
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _ = release_rx.recv();
            finished_tx.send(()).unwrap();
        });
        client.state().lifecycle = ClientLifecycle::Running(DatagoEngine {
            control: PipelineControl::new(samples_rx.clone()),
            samples_rx,
            feeder: None,
            worker: Some(worker),
        });

        // Model IO which cannot finish until the caller runs again after drop.
        let started = std::time::Instant::now();
        drop(client);
        assert!(
            started.elapsed() < super::STOP_GRACE_PERIOD / 2,
            "drop waited for workers on the caller's thread"
        );
        release_tx.send(()).unwrap();
        finished_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("background cleanup did not let the worker finish");
    }

    #[test]
    fn stale_reader_cleanup_cannot_take_a_restarted_engine() {
        let client = DatagoClient::new("{}".to_string());
        let (_samples_tx, samples_rx) = kanal::bounded(1);
        {
            let mut state = client.state();
            state.lifecycle = ClientLifecycle::Running(DatagoEngine {
                control: PipelineControl::new(samples_rx.clone()),
                samples_rx,
                feeder: None,
                worker: None,
            });
            state.generation = 2;
        }

        assert!(client.take_engine_for(1).is_none());
        assert!(matches!(
            client.state().lifecycle,
            ClientLifecycle::Running(_)
        ));
        assert!(client.take_engine_for(2).is_some());
        assert!(matches!(client.state().lifecycle, ClientLifecycle::Stopped));
    }

    #[cfg(test)]
    fn get_test_source() -> String {
        std::env::var("DATAROOM_TEST_SOURCE")
            .expect("DATAROOM_TEST_SOURCE environment variable not set")
    }

    #[cfg(test)]
    fn get_test_config() -> serde_json::Value {
        json!({
            "source_config": {
                "sources": get_test_source(),
                "sources_ne": "",
                "require_images": false,
                "require_embeddings": false,
                "tags": "",
                "tags_ne": "",
                "tags_all": "",
                "tags_ne_all": "",
                "tags_empty": "",
                "has_attributes": "",
                "lacks_attributes": "",
                "has_masks": "",
                "lacks_masks": "",
                "has_latents": "",
                "lacks_latents": "",
                "min_short_edge": 0,
                "max_short_edge": 0,
                "min_pixel_count": -1,
                "max_pixel_count": -1,
                "duplicate_state": -1,
                "attributes": "",
                "random_sampling": false,
                "page_size": 10,
            },
            "limit": 2,
            "rank": 0,
            "world_size": 1,
            "num_threads": 1,
            "max_connections": 1,
            "samples_buffer_size": 1
        })
    }

    #[test]
    fn test_start_stop() {
        let config = get_test_config();
        let client = DatagoClient::new(config.to_string());

        client.start();
        client.stop();
    }

    #[test]
    fn test_no_start() {
        let config = get_test_config();
        let client = DatagoClient::new(config.to_string());
        client.stop();
    }

    #[test]
    fn test_no_stop() {
        let config = get_test_config();
        let client = DatagoClient::new(config.to_string());
        client.start();
    }

    #[test]
    fn test_get_sample() {
        let config = get_test_config();
        let client = DatagoClient::new(config.to_string());
        let sample = client.get_sample();

        assert!(sample.is_some());
        assert!(!sample.unwrap().id.is_empty());
    }

    #[test]
    fn test_limit() {
        let limit = 10; // limit < page_size
        let mut config = get_test_config();
        config["limit"] = json!(limit);
        let client = DatagoClient::new(config.to_string());

        for _ in 0..limit {
            let sample = client.get_sample();
            assert!(sample.is_some());
            assert!(!sample.unwrap().id.is_empty());
        }

        let limit = 100; // limit > page_size
        let mut config = get_test_config();
        config["limit"] = json!(limit);
        let client = DatagoClient::new(config.to_string());

        for _ in 0..limit {
            let sample = client.get_sample();
            assert!(sample.is_some());
            assert!(!sample.unwrap().id.is_empty());
        }
    }

    #[cfg(test)]
    use log::debug;

    #[cfg(test)]
    fn check_image(img: &PythonImagePayload) {
        let payload = img.get_payload();
        assert!(!payload.data.is_empty());

        if payload.channels > 0 {
            // Raw image
            assert!(payload.channels == 3 || payload.channels == 1);
            assert!(payload.width > 0);
            assert!(payload.height > 0);
            assert!(
                payload.data.len() * 8
                    == payload.width
                        * payload.height
                        * payload.bit_depth
                        * payload.channels as usize
            );
        } else {
            // Encoded image
            assert!(payload.width > 0);
            assert!(payload.height > 0);
            assert!(!payload.data.is_empty());
            assert!(payload.channels == -1);

            // Check that we can decode the image
            let _img = image::load_from_memory(&payload.data).unwrap();
        }
    }

    #[test]
    fn test_fetch_image() {
        let mut config = get_test_config();
        config["source_config"]["require_images"] = json!(true);
        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        check_image(&sample.image);
    }

    #[test]
    fn test_extra_fields() {
        let mut config = get_test_config();
        config["source_config"]["require_images"] = json!(true);
        config["source_config"]["has_latents"] = "masked_image".into();
        config["source_config"]["has_masks"] = "segmentation_mask".into();

        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        check_image(&sample.image);

        assert!(sample.additional_images.contains_key("masked_image"));
        check_image(&sample.additional_images["masked_image"]);

        assert!(sample.masks.contains_key("segmentation_mask"));
        check_image(&sample.masks["segmentation_mask"]);
    }

    #[test]
    fn test_crop_resize() {
        let mut config = get_test_config();
        config["source_config"]["require_images"] = json!(true);
        config["source_config"]["has_latents"] = "masked_image".into();
        config["source_config"]["has_masks"] = "segmentation_mask".into();

        config["image_transform"] = json!(ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 224,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: false,
            image_to_rgb8: false,
            encode_format: crate::image_processing::EncodeFormat::default(),
            jpeg_quality: 92,
            pyramidal_rescale: None,
        });

        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        check_image(&sample.image);

        assert!(sample.additional_images.contains_key("masked_image"));
        check_image(&sample.additional_images["masked_image"]);

        assert!(sample.masks.contains_key("segmentation_mask"));
        check_image(&sample.masks["segmentation_mask"]);
    }

    #[test]
    fn test_img_compression() {
        let mut config = get_test_config();
        config["source_config"]["require_images"] = json!(true);
        config["source_config"]["has_latents"] = "masked_image".into();
        config["source_config"]["has_masks"] = "segmentation_mask".into();

        config["image_transform"] = json!(ImageTransformConfig {
            crop_and_resize: true,
            default_image_size: 224,
            downsampling_ratio: 16,
            min_aspect_ratio: 0.5,
            max_aspect_ratio: 2.0,
            pre_encode_images: true, // new part being tested
            image_to_rgb8: false,
            encode_format: crate::image_processing::EncodeFormat::default(),
            jpeg_quality: 92,
            pyramidal_rescale: None,
        });

        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        check_image(&sample.image);

        assert!(sample.additional_images.contains_key("masked_image"));
        check_image(&sample.additional_images["masked_image"]);

        assert!(sample.masks.contains_key("segmentation_mask"));
        check_image(&sample.masks["segmentation_mask"]);
    }

    #[test]
    fn test_tags() {
        let mut config = get_test_config();
        let tag = "v4_trainset_hq";

        // Test positive tags
        config["source_config"]["tags"] = tag.into();
        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        assert!(!sample.id.is_empty());
        assert!(sample.tags.contains(&tag.to_string()));
        client.stop();

        // Test negative tags
        config["source_config"]["tags"] = "".into();
        config["source_config"]["tags_ne"] = "v4_trainset_hq".into();
        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        assert!(!sample.id.is_empty());
        assert!(!sample.tags.contains(&tag.to_string()));
        client.stop();
    }

    #[test]
    fn test_tags_all() {
        let mut config = get_test_config();
        let tags = "v4_trainset_hq,photo";
        config["source_config"]["tags_all"] = tags.into();
        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        assert!(!sample.id.is_empty());
        // Check that sample.tags contains all the tags in the tags string
        for tag in tags.split(',') {
            assert!(sample.tags.contains(&tag.to_string()));
        }
        client.stop();
    }

    #[test]
    fn test_tags_ne() {
        let mut config = get_test_config();
        let tags = "v4_trainset_hq,photo";
        config["source_config"]["tags_ne"] = tags.into();
        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        assert!(!sample.id.is_empty());
        // Check that sample.tags does not contain any of the tags in the tags string
        debug!("{:?}", sample.tags);
        for tag in tags.split(',') {
            assert!(!sample.tags.contains(&tag.to_string()));
        }
        client.stop();
    }

    #[test]
    fn test_tags_empty() {
        let mut config = get_test_config();
        config["source_config"]["tags_empty"] = "true".into();
        config["source_config"]["tags_ne"] = "".into();
        config["source_config"]["tags"] = "".into();

        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some(), "Sample should be present");

        let sample = sample.unwrap();
        assert!(sample.tags.is_empty(), "Tags should be empty");
        client.stop();
    }

    #[test]
    fn test_tags_ne_all() {
        let mut config = get_test_config();
        let tag1 = "photo";
        let tag2 = "graphic";
        config["source_config"]["tags_ne_all"] = format!("{tag1},{tag2}").into();
        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        assert!(!sample.id.is_empty());
        // Assert that the sample does not contain both tags at the same time
        let has_first = sample.tags.contains(&tag1.to_string());
        let has_second = sample.tags.contains(&tag2.to_string());
        assert!(
            !(has_first && has_second),
            "Sample should not contain both tags at the same time"
        );
        client.stop();
    }

    #[test]
    fn test_attributes_filter() {
        let mut config = get_test_config();
        config["source_config"]["attributes"] = "aesthetic_score__gte:0.5".into();
        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        assert!(!sample.id.is_empty());
        assert!(sample.attributes.contains_key("aesthetic_score"));
        assert!(sample.attributes["aesthetic_score"].as_f64().unwrap() >= 0.5);
        client.stop();
    }

    #[test]
    fn test_pixel_count_filter() {
        let mut config = get_test_config();
        config["source_config"]["min_pixel_count"] = 1000000.into();
        config["source_config"]["max_pixel_count"] = 2000000.into();
        config["source_config"]["require_images"] = json!(true);
        let client = DatagoClient::new(config.to_string());

        let sample = client.get_sample();
        assert!(sample.is_some());

        let sample = sample.unwrap();
        assert!(!sample.id.is_empty());
        let payload = sample.image.get_payload();
        assert!(payload.width * payload.height >= 1000000);
        assert!(payload.width * payload.height <= 2000000);
        client.stop();
    }

    #[test]
    fn test_multiple_sources() {
        let limit = 10;
        let mut config = get_test_config();
        config["source_config"]["sources"] = "LAION_ART,LAION_AESTHETICS".into();
        config["limit"] = json!(limit);

        let client = DatagoClient::new(config.to_string());
        let sources = config["source_config"]["sources"]
            .as_str()
            .unwrap()
            .split(",")
            .collect::<Vec<&str>>();

        for _ in 0..limit {
            let sample = client.get_sample();
            assert!(sample.is_some());

            let sample = sample.unwrap();
            assert!(!sample.id.is_empty());
            debug!("{}", sample.source);
            assert!(sources.contains(&sample.source.as_str()));
        }
    }

    #[test]
    fn test_sources_ne() {
        let limit = 10;
        let mut config = get_test_config();
        config["source_config"]["sources"] = "LAION_ART,LAION_AESTHETICS".into();
        config["source_config"]["sources_ne"] = "LAION_ART".into();
        config["limit"] = json!(limit);

        debug!("{config}");
        let client = DatagoClient::new(config.to_string());

        for _ in 0..limit {
            let sample = client.get_sample();
            assert!(sample.is_some());

            let sample = sample.unwrap();
            assert!(!sample.id.is_empty());
            assert!(sample.source == "LAION_AESTHETICS");
        }
    }

    #[test]
    fn test_random_sampling() {
        let limit = 10;
        let mut config = get_test_config();
        config["source_config"]["random_sampling"] = json!(true);
        config["limit"] = json!(limit);

        // Fill in two sets with some results, and check that they are different
        let mut sample_set_1: HashSet<String> = HashSet::new();
        let mut sample_set_2: HashSet<String> = HashSet::new();

        let client_1 = DatagoClient::new(config.to_string());
        let client_2 = DatagoClient::new(config.to_string());

        for _ in 0..limit {
            sample_set_1.insert(client_1.get_sample().unwrap().id);
        }

        for _ in 0..limit {
            sample_set_2.insert(client_2.get_sample().unwrap().id);
        }
        assert!(sample_set_1 != sample_set_2);
    }

    #[test]
    fn test_ranks() {
        let mut config = get_test_config();
        let limit = 100;
        config["source_config"]["require_images"] = json!(false);
        config["source_config"]["world_size"] = json!(2);
        config["limit"] = json!(limit);

        // Fill in two sets with some results, and check that they are completely different
        let mut sample_set_1: HashSet<String> = HashSet::new();
        let mut sample_set_2: HashSet<String> = HashSet::new();

        config["source_config"]["rank"] = json!(0);
        let client_1 = DatagoClient::new(config.to_string());

        config["source_config"]["rank"] = json!(1);
        let client_2 = DatagoClient::new(config.to_string());

        for _ in 0..limit {
            sample_set_1.insert(client_1.get_sample().unwrap().id);
        }

        for _ in 0..limit {
            sample_set_2.insert(client_2.get_sample().unwrap().id);
        }

        // Check that the two sets are completely different
        assert!(sample_set_1.intersection(&sample_set_2).count() == 0);
    }
}

#[cfg(test)]
mod error_contract_tests {
    use super::*;
    use serde_json::json;
    use tempfile::TempDir;

    fn file_client(path: &std::path::Path) -> DatagoClient {
        DatagoClient::new(
            json!({
                "source_type": "file", "source_config": {"root_path": path},
                "limit": 10, "samples_buffer_size": 8,
            })
            .to_string(),
        )
    }

    fn install_worker(
        client: &DatagoClient,
        work: impl FnOnce() -> Result<(), String> + Send + 'static,
    ) {
        let (samples_tx, samples_rx) = kanal::bounded(1);
        let control = PipelineControl::new(samples_rx.clone());
        let (_, items_rx) = kanal::bounded::<()>(1);
        let worker = Some(control.spawn_worker(items_rx, samples_tx, 1, |_, _, _, _| {
            work().map(|_| crate::worker_utils::WorkerEnd::Exhausted)
        }));
        client.state().lifecycle = ClientLifecycle::Running(DatagoEngine {
            control,
            samples_rx,
            feeder: None,
            worker,
        });
    }

    #[test]
    fn exhaustion_and_bad_individual_images_are_not_failures() {
        let directory = TempDir::new().unwrap();
        std::fs::write(directory.path().join("bad.png"), b"corrupt").unwrap();
        image::RgbImage::new(2, 2)
            .save(directory.path().join("good.png"))
            .unwrap();
        let client = file_client(directory.path());
        assert!(client.try_get_sample().unwrap().is_some());
        assert!(client.try_get_sample().unwrap().is_none());
        assert!(client.try_get_sample().unwrap().is_none());
        let empty = TempDir::new().unwrap();
        assert!(file_client(empty.path())
            .try_get_sample()
            .unwrap()
            .is_none());
    }

    #[test]
    fn source_failure_ends_one_generation_and_explicit_restart_recovers() {
        let directory = TempDir::new().unwrap();
        let missing = directory.path().join("missing");
        let client = file_client(&missing);
        assert!(matches!(
            client.try_get_sample(),
            Err(DatagoError::Source(_))
        ));
        assert!(client.try_get_sample().unwrap().is_none());
        std::fs::create_dir(&missing).unwrap();
        image::RgbImage::new(2, 2)
            .save(missing.join("good.png"))
            .unwrap();
        client.start();
        assert!(client.try_get_sample().unwrap().is_some());
        assert!(client.try_get_sample().unwrap().is_none());
    }

    #[test]
    fn compatibility_read_returns_none_on_failure() {
        let directory = TempDir::new().unwrap();
        assert!(file_client(&directory.path().join("missing"))
            .get_sample()
            .is_none());
    }

    #[test]
    fn worker_panics_and_returned_errors_are_observable() {
        for panic in [true, false] {
            let client = DatagoClient::new("{}".into());
            install_worker(&client, move || {
                if panic {
                    panic!("injected worker panic");
                }
                Err("injected worker error".into())
            });
            let error = client.try_get_sample().unwrap_err();
            assert!(matches!(error, DatagoError::Worker(_)));
            assert!(error.to_string().contains("injected worker"));
            assert!(client.try_get_sample().unwrap().is_none());
        }
    }

    #[test]
    fn read_timeout_preserves_the_generation_and_its_later_failure() {
        let client = DatagoClient::new("{}".into());
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        install_worker(&client, move || {
            release_rx.recv().unwrap();
            Err("failure after a read timeout".into())
        });
        let generation = client.state().generation;
        for timeout in [Duration::ZERO, Duration::from_millis(5)] {
            assert_eq!(
                client.try_get_sample_timeout(timeout).unwrap_err(),
                DatagoError::Timeout
            );
            let state = client.state();
            assert_eq!(state.generation, generation);
            assert!(matches!(state.lifecycle, ClientLifecycle::Running(_)));
        }
        release_tx.send(()).unwrap();
        assert!(matches!(
            client.try_get_sample_timeout(Duration::from_secs(2)),
            Err(DatagoError::Worker(message)) if message.contains("failure after a read timeout")
        ));
        assert!(client.try_get_sample().unwrap().is_none());
    }

    #[test]
    fn explicit_stop_wakes_a_reader_without_an_error() {
        let client = std::sync::Arc::new(DatagoClient::new("{}".into()));
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        install_worker(&client, move || {
            release_rx.recv().unwrap();
            Ok(())
        });
        let reader = client.clone();
        let reader = std::thread::spawn(move || reader.try_get_sample());
        let stop_client = client.clone();
        let stop = std::thread::spawn(move || stop_client.stop());
        assert!(reader.join().unwrap().unwrap().is_none());
        release_tx.send(()).unwrap();
        stop.join().unwrap();
    }
}
