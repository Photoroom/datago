# Local file worker scheduling in Datago

The filesystem source ran faster when the worker that opens and decodes a file also prepares its output. The implementation is commit `90d3e3d`, based on upstream main at `169c0c1`. The timing includes creating the client, decoding every image and delivering NumPy arrays to Python.

## ImageNet-1K validation

All 50,000 original JPEGs were read on every pass. The machine was a Ryzen 9 5900HX with eight physical cores and sixteen logical CPUs. These runs used the normal OS scheduler, warm file data, a queue of 32 samples and a fresh Python process per pass. Resizing uses the standard Datago Lanczos3 square crop and resize.

| Output | Concurrent loads | Main, images/s | Candidate, images/s | Paired gain | Faster pairs | Median peak RSS, MiB |
|---|---:|---:|---:|---:|---:|---:|
| Original resolution | 8 | 3,582 | 3,734 | +4.3% | 8/8 | 308 → 345 |
| 224 × 224 | 8 | 2,534 | 2,771 | +9.5% | 8/8 | 333 → 351 |
| Original resolution | 16 | 4,552 | 5,275 | +16.0% | 8/8 | 562 → 471 |
| 224 × 224 | 16 | 3,260 | 3,749 | +13.6% | 8/8 | 566 → 475 |

The gain is the median of the paired throughput changes. Build order alternated after one excluded warm-up for each configuration. At eight workers, original-resolution reads went from 5.5 to 2.4 voluntary context switches per image. Resized reads went from 3.72 to 3.41 ms of process CPU time per image. At sixteen workers, original-resolution reads used about 2.98 ms of CPU per image in both versions. More CPU work ran concurrently in the candidate.

A second dataset comprised 100 training JPEGs from each of the 1,000 ImageNet classes, selected at evenly spaced positions by filename. On those 100,000 files, the sixteen-worker candidate won all four pairs for both outputs. Original-resolution delivery rose from 4,663 to 5,516 images/s (median paired gain 20.0%). At 224 × 224 it rose from 3,601 to 4,083 images/s (+13.4%). Both readers followed the same symlinks to the original files.

The small FakeImageNet fixture illustrates the importance of the full passes. With 800 local files and eight workers, original-resolution throughput was effectively tied (2,536 vs 2,530 images/s). The 224 × 224 comparison favored the candidate by 10.4% across six pairs.

On a private copy of the full validation split, the harness flushed and evicted each file’s data pages before every cold pass. Sampled page residency was 0% for both builds. At eight workers, end-to-end cold delivery increased from 3,039 to 3,110 images/s (+2.0% paired, four wins in four pairs). Directory metadata and the SSD’s own caches could remain warm.

The existing Rust-only filesystem example also measured a gain. At eight workers with its built-in 256-sample buffer, raw throughput rose from 3,710 to 3,982 images/s (+7.2% paired, four wins in four pairs). Each pass delivered the same 34,347,852,248 image bytes.

In another test, the entire Python process and all Rust threads were restricted to one logical CPU on each of the eight physical cores. The file candidate delivered 3,573 vs 2,957 images/s (+20.9% across six pairs). The main table uses the ordinary unrestricted process affinity.

## Worker behavior

On main, a filesystem task submits its file read and decode to the Tokio blocking pool, awaits the decoded image, and prepares the payload back on the async worker. The filesystem source already owns a worker runtime. Enumeration and the coordinator run on separate threads. When the runtime has one thread available per in-flight load, it can read, decode and transform there. The change retains the blocking pool when configured concurrency exceeds the available logical CPUs. The usual coordinator still handles the sample limit, skipped items, output backpressure and cancellation.

To test why the fallback matters, a process-local shim added 15 ms to each of 800 file opens. At a requested concurrency of 64, main reached 64 overlapping opens and delivered 2,612 images/s. Unconditional inline decoding reached 16 and delivered 876 images/s. The candidate reached 64 and delivered 2,565 images/s. These are single diagnostic passes. The observed concurrency is the meaningful result.

## Alternative implementations

Persistent async workers and direct publication from worker tasks both changed the shared scheduler. On the 50,000 validation images served as local WebDataset shards, main delivered 3,701 images/s. Direct publication delivered 3,652 and a persistent worker pool delivered 3,670. A dedicated blocking-worker pool did gain 5.5% on local original-resolution files in a three-pair screen, at the cost of a new dispatch queue, worker lifecycle and completion reporting.

A standalone Glommio probe compared buffered reads at depth four to synchronous reads on eight pinned physical cores. Both paths decoded every JPEG with the same Rust image library. With warm file data the medians were 3,775 images/s for Glommio and 4,019 for standard reads. With cold file data the medians were 3,610 and 3,528. Four paired runs used each condition. The cold run used a private copy on the workspace NVMe, with measured page residency of zero before every pass. The warm run used the original dataset on its own NVMe. These measurements cover native file I/O and decoding. [Glommio](https://github.com/DataDog/glommio)

Calling Tokio's `block_in_place` for every decode reduced raw throughput by 2.5% in a three-pair screen. Switching the whole Python process to jemalloc or tcmalloc changed median throughput by less than 1% in either direction at eight workers. Tcmalloc did reduce median peak RSS, from 336 to 222 MiB for original-resolution reads. That measurement covers the Python interpreter and all loaded libraries as well as Datago.

Profiling all 50,000 original-resolution validation images put 60% of main's sampled CPU time directly in JPEG entropy decoding and 11% in its AVX2 inverse DCT. This helps explain why changing the file I/O backend alone had a modest effect.

Retaining resize scratch space per worker and moving the finished pixels into the payload was a separate experiment on main. With eight workers resizing to 512 × 512 it gained 11.1% over two uninterrupted pairs. All 50,000 resized outputs matched, but median peak RSS grew from 357 to 434 MiB. The scratch buffers retain capacity up to the largest image seen on each thread. One additional pair crossed a host suspend and was excluded. The branch contains the file scheduling change only. Combining the two gains would require measuring them together.

## Correctness and coverage

For each of the 50,000 validation IDs, the candidate and the timed main build returned identical SHA-256 digests of the complete image bytes and matching shapes, dtypes and sample metadata, both at original size and after the 224 × 224 transform. Additional comparisons covered FakeImageNet files and WebDataset shards, PIL output, encoded PNG and JPEG, grayscale, alpha, 16-bit grayscale, odd dimensions and varying aspect ratios. The checks compare by ID because delivery follows worker completion.

The existing suites passed 134 Rust tests and 179 Python tests, including five live WebDataset tests. Formatting and Clippy passed. One opt-in GCS Rust smoke test is ignored by default. The separate live database suites need service credentials and were excluded. An additional process-local delayed-open probe exercised stopping and restarting the file client at concurrency settings 0, 1, 8 and 32. The blocked reader woke and stop returned in about 0.1 seconds in both builds.

The Rust run used `cargo test --locked --lib --tests -- --skip client::tests::test_`. The Python run covered `python/` with `test_datago_db.py` excluded and ran the live WebDataset module separately. Both the local database fixtures and the local S3 tests ran.

## Reproducing the Python benchmark

Use the same Python environment with NumPy and Pillow for both builds. In a checkout of `169c0c1`, build the baseline as follows.

```bash
PYO3_PYTHON="$(command -v python)" cargo build --locked --release --lib
mkdir -p /tmp/datago-base-build
cp target/release/libdatago.so /tmp/datago-base-build/datago.so
```

Repeat in the candidate checkout and copy its library to `/tmp/datago-candidate-build/datago.so`. Run the following command from the candidate checkout. Add `--resize` for 224 × 224 or set `--workers 16` for the sixteen-worker comparison.

```bash
python benchmarks/engine/repeat.py --images /path/to/imagenet1k/val \
    --baseline /tmp/datago-base-build --candidate /tmp/datago-candidate-build \
    --workers 8 --repeats 8
```

The runner starts a fresh Python process for each build and pass, alternates build order, consumes all 50,000 NumPy arrays and checks the delivered counts. Its warm-up is excluded. Pixel hashing was measured separately from throughput. Round −1 denotes a warm-up. In the private-copy runs, `private-repeat` denotes a repeated read with no explicit eviction. Pre-pass file-page residency for those measured repeats ranged from 23% to 69%. The individual measurements for the scheduling comparison are in [passes.csv](passes.csv).
