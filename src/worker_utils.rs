//! Scheduling policy shared by source workers. Source tasks prepare samples;
//! only this coordinator publishes them and counts successful deliveries.

use crate::source::LoadError;
use crate::structs::Sample;
use std::future::Future;
use tokio::sync::mpsc;
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;

/// Resolve the maximum number of in-flight processing tasks. `DATAGO_MAX_TASKS`
/// overrides `default`; unset or unparsable values fall back to it. An explicit
/// `0` is honored and serializes processing.
pub fn max_tasks_from_env(default: usize) -> usize {
    parse_max_tasks(std::env::var("DATAGO_MAX_TASKS").ok(), default)
}

/// How many times a failed download is attempted, from `DATAGO_MAX_RETRIES`.
pub fn max_retries_from_env() -> u8 {
    std::env::var("DATAGO_MAX_RETRIES")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(3)
}

fn parse_max_tasks(value: Option<String>, default: usize) -> usize {
    value
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(default)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WorkerEnd {
    Exhausted,
    LimitReached,
    Cancelled,
}

pub(crate) struct WorkerReport {
    pub delivered: usize,
    /// Completed loads that the source chose to skip.
    pub skipped: usize,
    pub end: WorkerEnd,
}

/// One item normally yields one sample, with no allocation or extra task.
/// A CPU-bound expansion can stream a bounded number of additional samples.
/// Dropping the receiver on limit, failure or cancellation unblocks the producer.
pub(crate) struct SampleBatch {
    pub first: Sample,
    tail: Option<SampleTail>,
}

struct SampleTail {
    rx: mpsc::Receiver<Sample>,
    task: JoinHandle<Result<(), String>>,
}

impl SampleTail {
    async fn next(&mut self) -> Result<Option<Sample>, String> {
        if let Some(sample) = self.rx.recv().await {
            return Ok(Some(sample));
        }
        // A closed channel can also mean a producer error or panic.
        (&mut self.task)
            .await
            .map_err(|e| format!("sample task failed: {e}"))??;
        Ok(None)
    }
}

impl SampleBatch {
    pub fn single(first: Sample) -> Self {
        Self { first, tail: None }
    }

    pub async fn spawn_blocking(
        produce: impl FnOnce(mpsc::Sender<Sample>) -> Result<(), String> + Send + 'static,
    ) -> Result<Self, LoadError> {
        // Let a common 4x4 pyramid (4 intermediate + 16 native crops)
        // finish in parallel with delivery of its overview. Larger grids
        // block here instead of allocating every remaining tile.
        const PREFETCH: usize = 4 + 16;
        let (tx, rx) = mpsc::channel(PREFETCH);
        let task = tokio::task::spawn_blocking(move || produce(tx));
        let mut tail = SampleTail { rx, task };
        // Only schedule this batch for delivery once its producer is running.
        // Otherwise queued producers could wait behind a pool full of blocked sends.
        let first = tail
            .next()
            .await
            .map_err(LoadError::Fatal)?
            .ok_or(LoadError::Skip)?;
        Ok(Self {
            first,
            tail: Some(tail),
        })
    }
}

/// Process at most `max_tasks` items concurrently and publish at most `limit`
/// successful samples. Failed items do not consume the delivery budget.
///
/// The input ends when its last sender is dropped: items still queued at that
/// point are processed first, so a feeder signals exhaustion by returning.
///
/// Input, task completion, and output backpressure all observe cancellation.
/// After input ends we keep selecting task completion against cancellation;
/// there is no separate, uncancellable final drain.
pub(crate) async fn run_worker<M, F, Fut>(
    metadata_rx: &kanal::Receiver<M>,
    samples_tx: kanal::Sender<Option<Sample>>,
    max_tasks: usize,
    limit: usize,
    cancel: &CancellationToken,
    process: F,
) -> Result<WorkerReport, String>
where
    M: Send + 'static,
    F: Fn(M, usize) -> Fut,
    Fut: Future<Output = Result<SampleBatch, LoadError>> + Send + 'static,
{
    let mut tasks: JoinSet<Result<SampleBatch, LoadError>> = JoinSet::new();
    let mut input_finished = false;
    let mut delivered = 0;
    let mut skipped = 0;
    // DATAGO_MAX_TASKS=0 historically means serial processing.
    let max_tasks = max_tasks.max(1);
    // A Kanal recv future can own an arriving message before its final poll.
    // Dropping it when another select branch wins loses that message. Keep the
    // same pinned future until it completes, then replace it with a fresh one.
    // Kanal 0.1.1's stream reuses a completed signal and can read a value twice.
    let metadata = metadata_rx.as_async().recv();
    tokio::pin!(metadata);

    let end = 'worker: loop {
        if delivered == limit {
            break WorkerEnd::LimitReached;
        }
        if input_finished && tasks.is_empty() {
            break WorkerEnd::Exhausted;
        }
        tokio::select! {
            biased;
            _ = cancel.cancelled() => break WorkerEnd::Cancelled,
            result = tasks.join_next(), if !tasks.is_empty() => {
                match result {
                    Some(Ok(Ok(SampleBatch { first, mut tail }))) => {
                        let mut next = Some(first);
                        while let Some(sample) = next {
                            let sent = tokio::select! {
                                biased;
                                _ = cancel.cancelled() => break 'worker WorkerEnd::Cancelled,
                                sent = samples_tx.as_async().send(Some(sample)) => sent,
                            };
                            if sent.is_err() {
                                break 'worker WorkerEnd::Cancelled;
                            }
                            delivered += 1;
                            if delivered == limit {
                                break 'worker WorkerEnd::LimitReached;
                            }
                            let Some(tail) = &mut tail else { break };
                            next = tokio::select! {
                                biased;
                                _ = cancel.cancelled() => break 'worker WorkerEnd::Cancelled,
                                result = tail.next() => result?,
                            };
                        }
                    }
                    Some(Ok(Err(LoadError::Skip))) => skipped += 1,
                    Some(Ok(Err(LoadError::Fatal(message)))) => return Err(message),
                    Some(Err(error)) => return Err(format!("sample task failed: {error}")),
                    None => {}
                }
            }
            received = &mut metadata,
                if !input_finished && tasks.len() < max_tasks.min(limit - delivered) => {
                match received {
                    Ok(item) => {
                        metadata.set(metadata_rx.as_async().recv());
                        // Cap each expansion at the remaining sample budget. Other
                        // tasks can finish first, so delivery still needs its own cap.
                        tasks.spawn(process(item, limit - delivered));
                    }
                    Err(_) => input_finished = true,
                }
            }
        }
    };

    // Dropping the JoinSet aborts unfinished tasks. The owner can now retire
    // the feeder before waiting for runtime shutdown.
    Ok(WorkerReport {
        delivered,
        skipped,
        end,
    })
}

#[cfg(test)]
mod tests {
    use super::{parse_max_tasks, run_worker, LoadError, SampleBatch, WorkerEnd};
    use crate::structs::{ImagePayload, PythonImagePayload, Sample};
    use std::time::Duration;
    use tokio_util::sync::CancellationToken;

    fn sample(id: usize) -> Sample {
        Sample {
            array: None,
            id: id.to_string(),
            source: "test".into(),
            image: PythonImagePayload::new(ImagePayload::default()),
            attributes: Default::default(),
            duplicate_state: 0,
            masks: Default::default(),
            additional_images: Default::default(),
            latents: Default::default(),
            coca_embedding: vec![],
            tags: vec![],
        }
    }

    #[tokio::test]
    async fn only_successful_deliveries_count_toward_exact_limit() {
        let (metadata_tx, metadata_rx) = kanal::bounded(32);
        let (samples_tx, samples_rx) = kanal::bounded(32);
        for id in 0..20 {
            metadata_tx.send(id).unwrap();
        }
        drop(metadata_tx);
        let report = run_worker(
            &metadata_rx,
            samples_tx,
            4,
            5,
            &CancellationToken::new(),
            |id, _| async move {
                if id % 3 == 0 {
                    Err(LoadError::Skip)
                } else {
                    Ok(SampleBatch::single(sample(id)))
                }
            },
        )
        .await
        .unwrap();
        let mut ids = Vec::new();
        while let Ok(Some(sample)) = samples_rx.recv() {
            let id = sample.id.parse::<usize>().unwrap();
            assert_ne!(id % 3, 0);
            ids.push(id);
        }
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(report.delivered, 5);
        assert_eq!(report.skipped, 3);
        assert_eq!(report.end, WorkerEnd::LimitReached);
        assert_eq!(ids.len(), 5);
    }

    #[tokio::test]
    async fn does_not_start_work_beyond_the_remaining_limit() {
        let (metadata_tx, metadata_rx) = kanal::bounded(16);
        let (samples_tx, _samples_rx) = kanal::bounded(16);
        for id in 0..10 {
            metadata_tx.send(id).unwrap();
        }
        drop(metadata_tx);
        let started = std::sync::atomic::AtomicUsize::new(0);
        let report = run_worker(
            &metadata_rx,
            samples_tx,
            8,
            2,
            &CancellationToken::new(),
            |id, _| {
                started.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                async move { Ok(SampleBatch::single(sample(id))) }
            },
        )
        .await
        .unwrap();
        assert_eq!(report.delivered, 2);
        assert_eq!(report.end, WorkerEnd::LimitReached);
        assert_eq!(started.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn expansion_budget_shrinks_after_each_batch() {
        let (metadata_tx, metadata_rx) = kanal::bounded(3);
        let (samples_tx, _samples_rx) = kanal::bounded(5);
        for id in 0usize..3 {
            metadata_tx.send(id).unwrap();
        }
        drop(metadata_tx);
        let report = run_worker(
            &metadata_rx,
            samples_tx,
            1,
            5,
            &CancellationToken::new(),
            |id, remaining| async move {
                assert_eq!(remaining, [5, 3, 1][id]);
                SampleBatch::spawn_blocking(move |tx| {
                    for i in 0..remaining.min(2) {
                        tx.blocking_send(sample(i)).unwrap();
                    }
                    Ok(())
                })
                .await
            },
        )
        .await
        .unwrap();
        assert_eq!(report.delivered, 5);
        assert_eq!(report.end, WorkerEnd::LimitReached);
    }

    #[tokio::test]
    async fn limit_releases_producer_without_building_the_entire_batch() {
        let (metadata_tx, metadata_rx) = kanal::bounded(1);
        let (samples_tx, samples_rx) = kanal::bounded(2);
        metadata_tx.send(1).unwrap();
        drop(metadata_tx);
        let (done, mut stopped) = tokio::sync::mpsc::channel(1);
        let report = run_worker(
            &metadata_rx,
            samples_tx,
            1,
            2,
            &CancellationToken::new(),
            |_, _| {
                let done = done.clone();
                SampleBatch::spawn_blocking(move |tx| {
                    // Model an in-flight batch whose budget exceeds what remains.
                    for i in 0..100 {
                        if tx.blocking_send(sample(i)).is_err() {
                            done.try_send(i).unwrap();
                            return Ok(());
                        }
                    }
                    panic!("worker did not apply backpressure")
                })
            },
        )
        .await
        .unwrap();
        assert_eq!(report.end, WorkerEnd::LimitReached);
        assert_eq!(report.delivered, 2);
        assert_eq!(samples_rx.recv().unwrap().unwrap().id, "0");
        assert_eq!(samples_rx.recv().unwrap().unwrap().id, "1");
        assert!(
            tokio::time::timeout(Duration::from_secs(2), stopped.recv())
                .await
                .unwrap()
                .unwrap()
                < 100
        );
    }

    #[tokio::test]
    async fn expansion_failure_after_first_sample_is_not_exhaustion() {
        for panic in [false, true] {
            let (metadata_tx, metadata_rx) = kanal::bounded(1);
            let (samples_tx, _samples_rx) = kanal::bounded(2);
            metadata_tx.send(1).unwrap();
            drop(metadata_tx);
            let error = run_worker(
                &metadata_rx,
                samples_tx,
                1,
                10,
                &CancellationToken::new(),
                |_, _| {
                    SampleBatch::spawn_blocking(move |tx| {
                        tx.blocking_send(sample(1)).unwrap();
                        assert!(!panic, "injected panic");
                        Err("injected producer error".into())
                    })
                },
            )
            .await
            .err()
            .unwrap();
            assert!(
                error.contains(if panic {
                    "sample task failed"
                } else {
                    "injected producer error"
                }),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn cancellation_after_end_of_input_aborts_pending_work() {
        let (metadata_tx, metadata_rx) = kanal::bounded(2);
        let (samples_tx, _samples_rx) = kanal::bounded(2);
        metadata_tx.send(1).unwrap();
        drop(metadata_tx); // End of input: the queued item is still processed.
        let cancel = CancellationToken::new();
        let mut worker = Box::pin(run_worker(
            &metadata_rx,
            samples_tx,
            4,
            10,
            &cancel,
            |_: usize, _| std::future::pending::<Result<SampleBatch, LoadError>>(),
        ));
        // Poll through the buffered item and end of input, leaving one load pending.
        assert!(futures::poll!(worker.as_mut()).is_pending());
        cancel.cancel();
        let report = tokio::time::timeout(Duration::from_secs(2), worker)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(report.delivered, 0);
        assert_eq!(report.skipped, 0);
        assert_eq!(report.end, WorkerEnd::Cancelled);
    }

    #[tokio::test]
    async fn cancellation_releases_output_backpressure() {
        let (metadata_tx, metadata_rx) = kanal::bounded(2);
        let (samples_tx, _samples_rx) = kanal::bounded(1);
        samples_tx.send(Some(sample(0))).unwrap(); // Consumer is not draining.
        metadata_tx.send(1).unwrap();
        let cancel = CancellationToken::new();
        let worker_cancel = cancel.clone();
        let (started_tx, started_rx) = kanal::bounded(1);
        let worker = tokio::spawn(async move {
            run_worker(
                &metadata_rx,
                samples_tx,
                1,
                10,
                &worker_cancel,
                move |id, _| {
                    started_tx.send(()).unwrap();
                    async move { Ok(SampleBatch::single(sample(id))) }
                },
            )
            .await
        });
        started_rx.as_async().recv().await.unwrap();
        tokio::task::yield_now().await;
        cancel.cancel();
        let report = tokio::time::timeout(Duration::from_secs(2), worker)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(report.delivered, 0);
        assert_eq!(report.end, WorkerEnd::Cancelled);
    }

    #[tokio::test]
    async fn completed_task_does_not_discard_arriving_metadata() {
        let (metadata_tx, metadata_rx) = kanal::bounded(2);
        let (samples_tx, samples_rx) = kanal::bounded(4);
        let prepared = std::sync::Arc::new(tokio::sync::Notify::new());
        let cancel = CancellationToken::new();
        metadata_tx.send(0).unwrap();
        let mut worker = Box::pin(run_worker(
            &metadata_rx,
            samples_tx,
            2,
            10,
            &cancel,
            |id, _| {
                let prepared = prepared.clone();
                async move {
                    if id == 0 {
                        prepared.notify_one();
                    }
                    Ok(SampleBatch::single(sample(id)))
                }
            },
        ));

        // Start the first task and leave the coordinator awaiting more metadata.
        assert!(futures::poll!(worker.as_mut()).is_pending());
        prepared.notified().await;
        // Both task completion and the metadata receive are now ready. The
        // biased select handles completion first; the receive must survive it.
        metadata_tx.send(1).unwrap();
        assert!(futures::poll!(worker.as_mut()).is_pending());
        drop(metadata_tx);

        let report = worker.await.unwrap();
        assert_eq!(report.delivered, 2);
        assert_eq!(report.end, WorkerEnd::Exhausted);
        let mut ids = Vec::new();
        while let Ok(Some(sample)) = samples_rx.recv() {
            ids.push(sample.id);
        }
        ids.sort();
        assert_eq!(ids, ["0", "1"]);
    }

    #[tokio::test]
    async fn repeated_pending_receive_does_not_replay_metadata() {
        // Copy metadata exposes a replay without double-freeing an owned payload.
        let (metadata_tx, metadata_rx) = kanal::bounded(2);
        let (samples_tx, _samples_rx) = kanal::bounded(4);
        let processed = std::sync::Mutex::new(Vec::new());
        let cancel = CancellationToken::new();
        let mut worker = Box::pin(run_worker(
            &metadata_rx,
            samples_tx,
            4,
            10,
            &cancel,
            |id: usize, _| {
                processed.lock().unwrap().push(id);
                std::future::pending::<Result<SampleBatch, LoadError>>()
            },
        ));

        // Force two separate waits on an empty queue. A reused receive signal
        // must not report its previous delivery as another completed receive.
        assert!(futures::poll!(worker.as_mut()).is_pending());
        metadata_tx.send(7).unwrap();
        assert!(futures::poll!(worker.as_mut()).is_pending());
        assert!(futures::poll!(worker.as_mut()).is_pending());
        metadata_tx.close().unwrap();
        assert_eq!(*processed.lock().unwrap(), [7]);
    }

    #[test]
    fn unset_and_invalid_max_tasks_fall_back_to_default() {
        // The original bug: an unset DATAGO_MAX_TASKS was parsed as 0, which
        // serialized the HTTP/WDS workers instead of using the CPU default.
        assert_eq!(parse_max_tasks(None, 16), 16);
        assert_eq!(parse_max_tasks(Some(String::new()), 16), 16);
        assert_eq!(parse_max_tasks(Some("garbage".to_string()), 16), 16);
    }

    #[test]
    fn explicit_max_tasks_is_honored() {
        assert_eq!(parse_max_tasks(Some("8".to_string()), 16), 8);
        assert_eq!(parse_max_tasks(Some("0".to_string()), 16), 0);
    }
}
