//! The seam between front ends and the back end.
//!
//! A front end is a [`Source`]: it knows where samples come from (`enumerate`)
//! and how to prepare one of them (`load`). The back end is [`launch`]: it owns
//! the queues, the threads and runtime, bounded concurrency, the sample limit,
//! cancellation and failure reporting, identically for every source.
//!
//! ```text
//!  feeder thread (runtime)      worker thread (runtime)              reader
//!  Source::enumerate ─ items ─► Source::load × max_tasks ─ samples ─► client
//! ```
//!
//! The engine creates the runtimes for both async stages and handles
//! cancellation. A source can specify how many threads enumeration needs.
//!
//! To add a source, implement [`Source`], add a `SourceType` variant in
//! `config.rs`, and dispatch that variant to `launch` in `client.rs`.

use crate::error::DatagoError;
use crate::image_processing::{ARAwareTransform, ImageEncoding, PyramidalRescaleConfig};
use crate::pipeline::PipelineControl;
use crate::structs::{DatagoEngine, Sample};
use crate::worker_utils::{max_tasks_from_env, run_worker};
use log::{debug, info};
use serde::de::DeserializeOwned;
use std::future::Future;
use std::sync::Arc;

#[derive(Debug)]
pub(crate) enum LoadError {
    Skip,
    Fatal(String),
}

/// What the client configuration hands to every source.
pub(crate) struct SourceContext {
    pub image_transform: Arc<Option<ARAwareTransform>>,
    pub pyramidal_rescale: Option<PyramidalRescaleConfig>,
    pub encoding: ImageEncoding,
    pub max_connections: usize,
    pub pass: u64,
}

pub(crate) struct CachedSourceContext<'a> {
    pub settings: &'a SourceContext,
    pub job_cache: &'a crate::disk_cache::JobCache,
}

/// Where samples come from. One value is shared by the feeder thread and all
/// the loading tasks, so it is the natural home for state they have in common
/// (a connection pool, the parsed configuration).
pub(crate) trait Source<C = SourceContext>: Send + Sync + Sized + 'static {
    /// Names the source in logs and configuration errors.
    const NAME: &'static str;

    /// Deserialized from the client's `source_config`.
    type Config: DeserializeOwned;

    /// One unit of work: enumerated by the feeder, loaded by a worker task.
    type Item: Send + 'static;

    /// Check the configuration and build the source. An error rejects the
    /// configuration before any queue or thread exists.
    fn new(config: Self::Config, context: &C) -> Result<Self, String>;

    /// Send every candidate item, then return. A failed send means the worker
    /// has retired: return `Ok`. An error fails the pass while it is still
    /// running. The engine drops this future once the pass is cancelled, so
    /// blocking work must go to `spawn_blocking` and stop on a failed send.
    fn enumerate(
        &self,
        items: kanal::Sender<Self::Item>,
    ) -> impl Future<Output = Result<(), String>> + Send;

    /// Skipped samples do not count toward the limit. A fatal error ends the pass.
    fn load(&self, item: Self::Item) -> impl Future<Output = Result<Sample, LoadError>> + Send;

    /// Load one or more samples from a single enumerated item. Sources that expand
    /// one item into multiple samples (e.g. pyramidal tiling) override this.
    fn load_many(
        &self,
        item: Self::Item,
        _limit: usize,
    ) -> impl Future<
        Output = Result<
            impl IntoIterator<Item = Sample, IntoIter: Send> + Send + 'static + use<Self, C>,
            LoadError,
        >,
    > + Send {
        async move { self.load(item).await.map(std::iter::once) }
    }

    /// How many `load` calls may be in flight at once.
    fn max_tasks(&self) -> usize {
        max_tasks_from_env(num_cpus::get())
    }

    /// Threads of the runtime running `enumerate`. One is plenty to page
    /// through an API; raise it when enumeration does CPU work of its own.
    fn enumeration_threads(&self) -> usize {
        1
    }

    /// How many enumerated items may wait for a loading task.
    fn queue_capacity(&self, samples_buffer: usize) -> usize {
        samples_buffer * 2
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Start a fresh shuffle for each pass, mixing `pass` and `rank` into `seed`
/// so restarting a client advances epochs and ranks do not hit the same shards
/// in lockstep while keeping each `(seed, pass, rank)` tuple deterministic.
pub(crate) fn sampling_rng(seed: Option<u64>, pass: u64, rank: usize) -> rand::rngs::StdRng {
    use rand::{rngs::StdRng, SeedableRng};
    seed.map_or_else(StdRng::from_os_rng, |seed| {
        let mixed = splitmix64(seed)
            ^ splitmix64(pass.wrapping_mul(0x517c_c1b7_2722_0a95).wrapping_add(1))
            ^ splitmix64(
                (rank as u64)
                    .wrapping_mul(0x94d0_49bb_1331_11eb)
                    .wrapping_add(2),
            );
        StdRng::seed_from_u64(splitmix64(mixed))
    })
}

/// Sources shard their samples over `world_size` ranks; one rank by default.
pub(crate) fn default_world_size() -> usize {
    1
}

/// Reject a `rank` outside of `0..world_size`.
pub(crate) fn check_partition(rank: usize, world_size: usize) -> Result<(), String> {
    if world_size == 0 {
        return Err("world_size must be greater than 0".into());
    }
    if rank >= world_size {
        return Err(format!(
            "rank {rank} must be less than world_size {world_size}"
        ));
    }
    Ok(())
}

/// Start one pass over `S`, or reject its configuration before any queue or
/// thread exists.
pub(crate) fn launch<S: Source>(
    source_config: &serde_json::Value,
    context: &SourceContext,
    samples_buffer: usize,
    limit: usize,
) -> Result<DatagoEngine, DatagoError> {
    launch_with_context::<S, _>(source_config, context, samples_buffer, limit)
}

pub(crate) fn launch_with_context<S: Source<C>, C>(
    source_config: &serde_json::Value,
    context: &C,
    samples_buffer: usize,
    limit: usize,
) -> Result<DatagoEngine, DatagoError> {
    let rejected =
        |error: String| DatagoError::Configuration(format!("{} source: {error}", S::NAME));
    let config = serde_json::from_value(source_config.clone())
        .map_err(|error| rejected(error.to_string()))?;
    let source = S::new(config, context).map_err(rejected)?;
    info!("Using {} as source", S::NAME);
    Ok(start_engine(Arc::new(source), samples_buffer, limit))
}

/// Wire the pipeline: a feeder thread enumerating items and a worker thread
/// loading them into the returned engine's sample queue.
fn start_engine<S: Source<C>, C>(
    source: Arc<S>,
    samples_buffer: usize,
    limit: usize,
) -> DatagoEngine {
    // Both queues are bounded: every stage pauses once the reader stops pulling.
    let (items_tx, items_rx) = kanal::bounded(source.queue_capacity(samples_buffer));
    let (samples_tx, samples_rx) = kanal::bounded(samples_buffer);
    let control = PipelineControl::new(samples_rx.clone());

    let feeder = control.spawn_feeder(items_tx, source.enumeration_threads(), {
        let source = source.clone();
        move |items_tx| async move { source.enumerate(items_tx).await }
    });
    // Loading is mostly CPU work: no point in more threads than tasks.
    let max_tasks = source.max_tasks();
    let worker_threads = num_cpus::get().min(max_tasks);
    let worker = control.spawn_worker(
        items_rx,
        samples_tx,
        worker_threads,
        move |runtime, items, samples, cancel| {
            let report = runtime.block_on(run_worker(
                items,
                samples,
                max_tasks,
                limit,
                cancel,
                move |item, remaining| {
                    let source = source.clone();
                    async move { source.load_many(item, remaining).await }
                },
            ))?;
            debug!(
                "{} source: {} samples delivered, {} skipped",
                S::NAME,
                report.delivered,
                report.skipped
            );
            Ok(report.end)
        },
    );

    DatagoEngine {
        control,
        samples_rx,
        feeder: Some(feeder),
        worker: Some(worker),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structs::{ImagePayload, PythonImagePayload};
    use serde::Deserialize;
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    const READ_TIMEOUT: Duration = Duration::from_secs(5);

    #[derive(Default, Deserialize)]
    #[serde(default)]
    struct CountingConfig {
        count: usize,
        fail_enumeration: bool,
        panic_on: Option<usize>,
        reject: bool,
    }

    /// Enumerates `0..count`; multiples of three are unreadable.
    struct CountingSource {
        config: CountingConfig,
        in_flight: AtomicUsize,
        most_in_flight: AtomicUsize,
    }

    impl CountingSource {
        const MAX_TASKS: usize = 3;
    }

    impl Source for CountingSource {
        const NAME: &'static str = "counting";
        type Config = CountingConfig;
        type Item = usize;

        fn new(config: Self::Config, _context: &SourceContext) -> Result<Self, String> {
            if config.reject {
                return Err("injected configuration error".into());
            }
            Ok(Self {
                config,
                in_flight: AtomicUsize::new(0),
                most_in_flight: AtomicUsize::new(0),
            })
        }

        async fn enumerate(&self, items: kanal::Sender<usize>) -> Result<(), String> {
            for item in 0..self.config.count {
                if items.as_async().send(item).await.is_err() {
                    return Ok(());
                }
            }
            if self.config.fail_enumeration {
                return Err("injected enumeration failure".into());
            }
            Ok(())
        }

        async fn load(&self, item: usize) -> Result<Sample, LoadError> {
            let in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.most_in_flight.fetch_max(in_flight, Ordering::SeqCst);
            tokio::task::yield_now().await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);

            assert_ne!(Some(item), self.config.panic_on, "injected loading panic");
            if item.is_multiple_of(3) {
                return Err(LoadError::Skip);
            }
            Ok(Sample {
                array: None,
                id: item.to_string(),
                source: Self::NAME.into(),
                image: PythonImagePayload::new(ImagePayload::default()),
                attributes: HashMap::new(),
                duplicate_state: 0,
                masks: HashMap::new(),
                additional_images: HashMap::new(),
                latents: HashMap::new(),
                coca_embedding: vec![],
                tags: vec![],
            })
        }

        fn max_tasks(&self) -> usize {
            Self::MAX_TASKS
        }
    }

    fn context() -> SourceContext {
        SourceContext {
            image_transform: Arc::new(None),
            pyramidal_rescale: None,
            encoding: ImageEncoding::default(),
            max_connections: 1,
            pass: 0,
        }
    }

    fn start(config: serde_json::Value, limit: usize) -> DatagoEngine {
        launch::<CountingSource>(&config, &context(), 2, limit).unwrap()
    }

    fn join(mut engine: DatagoEngine) {
        engine.feeder.take().unwrap().join().unwrap();
        engine.worker.take().unwrap().join().unwrap();
    }

    /// Read until the sample queue closes, as the client does.
    fn drain(engine: &DatagoEngine) -> Vec<usize> {
        let mut ids = Vec::new();
        while let Ok(Some(sample)) = engine.samples_rx.recv_timeout(READ_TIMEOUT) {
            ids.push(sample.id.parse().unwrap());
        }
        ids.sort_unstable();
        ids
    }

    #[test]
    fn delivers_every_loadable_item_then_closes_the_queue() {
        let engine = start(json!({"count": 10}), 100);
        assert_eq!(drain(&engine), [1, 2, 4, 5, 7, 8]);
        assert!(engine.control.error().is_none());
        // Exhaustion is the queue closing, not a marker sample.
        assert!(engine.samples_rx.recv().is_err());
    }

    #[test]
    fn an_empty_source_is_exhausted_not_failed() {
        let engine = start(json!({"count": 0}), 100);
        assert!(drain(&engine).is_empty());
        assert!(engine.control.error().is_none());
    }

    #[test]
    fn stops_at_the_limit_and_retires_the_feeder() {
        // Far more items than the bounded queues hold: the feeder can only
        // finish once reaching the limit closes the item queue under it.
        let engine = start(json!({"count": 100_000}), 5);
        assert_eq!(drain(&engine).len(), 5);
        assert!(engine.control.error().is_none());
        join(engine);
    }

    #[test]
    fn enumeration_failure_is_a_source_error() {
        let engine = start(json!({"count": 3, "fail_enumeration": true}), 100);
        drain(&engine);
        assert_eq!(
            engine.control.error(),
            Some(DatagoError::Source("injected enumeration failure".into()))
        );
    }

    #[test]
    fn loading_panic_is_a_worker_error() {
        let engine = start(json!({"count": 20, "panic_on": 13}), 100);
        drain(&engine);
        assert!(matches!(
            engine.control.error(),
            Some(DatagoError::Worker(message)) if message.contains("sample task failed")
        ));
    }

    #[test]
    fn invalid_configuration_names_the_source_and_starts_nothing() {
        let error =
            launch::<CountingSource>(&json!({"count": "many"}), &context(), 2, 1).unwrap_err();
        assert!(matches!(
            error,
            DatagoError::Configuration(message) if message.starts_with("counting source: ")
        ));
    }

    #[test]
    fn a_source_can_reject_its_configuration() {
        let error =
            launch::<CountingSource>(&json!({"reject": true}), &context(), 2, 1).unwrap_err();
        assert_eq!(
            error,
            DatagoError::Configuration("counting source: injected configuration error".into())
        );
    }

    #[test]
    fn concurrency_is_bounded_by_the_source() {
        let config = CountingConfig {
            count: 300,
            ..Default::default()
        };
        let source = Arc::new(CountingSource::new(config, &context()).unwrap());
        let engine = start_engine(source.clone(), 2, 1000);
        assert_eq!(drain(&engine).len(), 200);
        let most_in_flight = source.most_in_flight.load(Ordering::SeqCst);
        assert!(
            (1..=CountingSource::MAX_TASKS).contains(&most_in_flight),
            "{most_in_flight} tasks in flight"
        );
    }

    #[test]
    fn stopping_releases_a_feeder_and_worker_blocked_on_full_queues() {
        let engine = start(json!({"count": 100_000}), 100_000);
        // Nobody reads: both queues fill up and both producers block.
        engine.close();
        assert!(engine.control.error().is_none());
        join(engine);
    }

    #[test]
    fn sampling_rng_mixes_seed_pass_and_rank_without_trivial_collisions() {
        use rand::RngCore;
        let sample = |seed, pass, rank| sampling_rng(Some(seed), pass, rank).next_u64();

        assert_eq!(sample(42, 0, 0), sample(42, 0, 0));
        assert_ne!(sample(42, 0, 0), sample(43, 0, 0));
        assert_ne!(sample(42, 0, 0), sample(42, 1, 0));
        assert_ne!(sample(42, 0, 0), sample(42, 0, 1));
        assert_ne!(sample(0, 1, 0), sample(1, 0, 0));
        assert_ne!(sample(42, 1, 0), sample(42, 0, 1));
    }
}
