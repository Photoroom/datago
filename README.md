# datago

[![Rust](https://github.com/Photoroom/datago/actions/workflows/rust.yml/badge.svg)](https://github.com/Photoroom/datago/actions/workflows/rust.yml)
[![Rust-py](https://github.com/Photoroom/datago/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Photoroom/datago/actions/workflows/ci-cd.yml)

A Rust-written data loader which can be used as a python module. Handles several data sources, from local files to webdataset or a VectorDB focused http stack like our open sourced [dataroom](https://github.com/Photoroom/dataroom). Focused on image data at the moment, could also easily be more generic.

Datago handles, outside of the Python GIL

- per sample IO
- deserialization (jpg and png decompression)
- some optional vision processing (aligning different image payloads)
- optional serialization

Images can be returned as PIL objects or read-only NumPy views over shared Rust
storage. The Zarr source **(alpha)** returns a whole local or S3-backed array or
each leading-axis slice as a read-only NumPy ndarray by default. It also supports
[image transforms](#read-zarr-samples-as-images). All four sources support bounded buffering, cancellation,
and distributed loading through source-specific rank/world-size settings.

![The selected source feeds a bounded queue. Multiple Rust workers load samples concurrently into a shared buffer. Python releases the GIL while waiting for the next sample.](assets/datago-pipeline.png)

<details> <summary><strong>Use it</strong></summary>

You can simply install datago with `[uv] pip install datago`

## Use the package from Python
Please note that in all the of the following cases, you can directly get an IterableDataset (torch compatible) with the following code snippet

```python
from dataset import DatagoIterDataset

client_config = {
    "source_type": "file",
    "source_config": {"root_path": "/path/to/images"},
    "limit": 2000,
    "samples_buffer_size": 256,
    "image_format": "numpy",  # Omit for PIL output.
}
datago_dataset = DatagoIterDataset(client_config, return_python_types=True)
```

With `return_python_types=True`, samples are dictionaries whose images follow the
configured `image_format`.

### Image output

| API / setting | Result |
| --- | --- |
| `client.get_sample()` | Sample and image wrappers with metadata and explicit conversion methods |
| `client.get_sample_auto_convert()`, `"image_format": "pil"` (default) | Dictionary containing PIL images |
| `client.get_sample_auto_convert()`, `"image_format": "numpy"` | Dictionary containing NumPy arrays for images, masks, and additional images |

Set `"image_format": "numpy"` in the client configuration to avoid materializing
PIL images. Raw arrays are read-only views over shared Rust pixels and remain valid
after the sample or client is dropped. Use `array.copy()` for writable storage.
For PyTorch, use `torch.from_numpy(array.copy())` before any tensor mutation:
`torch.from_numpy(array)` shares the read-only Rust storage, and writing through
that tensor is unsupported. `torch.tensor(array)` also makes an independent copy.
Single-channel arrays have shape `(H, W)`; multi-channel arrays use `(H, W, C)`.
Their dtype preserves the source: `uint8`, `uint16`, or `float32`.

`sample.image.to_numpy_array()` and `sample.image.to_pil_image()` also convert
individual images. PIL supports 16-bit grayscale, but wider multi-channel images
raise `ValueError`; use NumPy to preserve their precision, or explicitly set
`"image_config": {"crop_and_resize": false, "image_to_rgb8": true}` to convert
to 8-bit RGB. PIL results have independent writable storage. Missing images in
metadata-only samples become `None` in either output format; malformed image
payloads and unsupported conversions raise ordinary Python exceptions.

`image_format` accepts `pil` and `numpy` case-insensitively. Invalid configuration
errors identify the field; unknown top-level keys remain accepted but are logged
as warnings when logging is enabled (`initialize_logging("warn")`).

Cloning a sample or calling `get_payload()` shares its immutable pixels. Reading
`payload.data` returns an owned byte copy; assigning to it replaces that wrapper's
storage without invalidating existing views. Raw metadata properties (`width`,
`height`, `size`, `mode`, `palette`) avoid constructing a PIL image. For encoded
PNG/JPEG, `mode` inspects the decoder header without materializing pixels; it raises
the same error as PIL conversion if the pixel type cannot be represented in PIL.

Decoded buffers are retained in `Arc<Vec<u8>>`: sharing ownership moves the
existing allocation rather than copying pixels into a new reference-counted slice.

With `pre_encode_images=True`, the buffer protocol exposes compressed bytes.
Use `to_numpy_array()` or `to_pil_image()` to decode them. Decoding runs natively
outside the GIL and preserves channels and precision; decoded output requires a
new allocation rather than a view over the compressed stream.
PIL output is an eagerly decoded plain `Image`, without the former lazy
`JpegImageFile`/`PngImageFile` type or its `.format`/`.info` metadata contract.

### Lifecycle and cancellation

Python sample reads try the ready queue without releasing the GIL, then release it
while waiting and poll Python signals every 100 ms. Python delivers SIGINT handlers
on the main thread only. If a reader runs in a background thread, handle Ctrl-C on
the main thread by calling `client.stop()`; that cancellation is safe while the
reader is waiting. `stop()` closes both pipeline queues, releases the GIL while
joining, and returns after a short grace period if native work is still in flight.
Remaining thread handles are retained by a cleanup reaper rather than detached.
Prefer `try/finally` with `client.stop()` for explicit cleanup. Cancellation remains
active after metadata ends and while the output queue is full. Async downloads and
queued work are cancelled; already-running blocking IO or computation may continue
in the background until the native operation returns. The native Rust client
retains its blocking API. Reads do not silently restart: once the stream is
exhausted (or `stop()` has been called) `get_sample()` returns `None`, and you must
call `start()` again to begin a new pass.

Waiting on an empty queue also lets other Python threads run. For very cheap
samples, GIL contention can reduce throughput compared with a reader that keeps
the GIL; queued samples still use the fast path without releasing it.
`live_cleanup_threads()` counts cleanup reapers, not all native threads or
blocking-pool tasks that outlive runtime shutdown.

Workers count successfully published samples: `limit` is an upper bound on delivery,
including under concurrency. Unreadable items do not consume that budget, although
a finite source may end before reaching the limit. File and DB feeders keep
supplying candidates until that limit is satisfied or their source is exhausted;
there is no fixed allowance for bad images. In-flight tasks are also capped
by the remaining delivery budget, so a small limit does not start a full worker pool.
Reaching the limit cancels pending source requests and lets readers drain samples
already in the output queue.
WebDataset samples require a readable reference image (`reference_image_type`);
missing or corrupt references are skipped. Additional images use the reference
image's target aspect ratio, regardless of their order in the archive.
If a shard download fails partway through, retries read the same shard from
the beginning and skip samples already queued.
WebDataset keys retain directory prefixes (for example, `train/0000.seg.png`
belongs to `train/0000`). `reference_image_type` selects the full field name,
case-insensitively: `png` selects `0000.png`, while `right.png` selects
`0000.right.png`. Other images, including those with the same final extension,
are returned in `additional_images` under their archive filenames. Text attribute
keys retain the full field name in lowercase, such as `caption.json` and `json`.

Sequential single-rank filesystem reads stream paths in sorted directory order.
Global shuffling and distributed filesystem reads enumerate all candidate paths
before delivering samples. Distributed ranks take balanced, disjoint contiguous
slices of this deterministic ordering, then shuffle within their slice if requested.
Enumeration remains cancellable, but these modes need memory proportional to the
number of candidate paths and have a longer startup on large trees.

### Seeded shuffling

Set `"random_sampling": true` and `"seed": 42` inside `source_config` to repeat
the shuffle when the source listing and rank configuration are unchanged. The seed is an unsigned 64-bit
integer, including zero. Omit it for a fresh unseeded shuffle. Restarting the
same client with `start()` mixes the pass index into the seed so consecutive
epochs get fresh, reproducible orders; constructing a new client with the same
seed replays the sequence from pass 0. Each rank also mixes its `rank` into the
seed so distributed WebDataset ranks do not fetch the same shards in lockstep.
Unknown keys inside `source_config` are rejected at startup.

| Source | What gets shuffled |
| --- | --- |
| File | The files assigned to the current rank. |
| WebDataset | The shard launch order. Samples within each tar keep their archive order during enumeration. |
| Zarr | The rank’s stores in a collection, or its leading-axis slices in a single array. |
| DB | Not supported yet (`seed` is rejected at startup; unseeded `random_sampling: true` uses Dataroom’s random endpoint). |

Workers still deliver samples as they finish. For exact replay of the delivered
IDs, use `DATAGO_MAX_TASKS=1` and, for WebDataset, `concurrent_downloads: 1`.
With concurrent shard downloads, samples from different shards can interleave.

### Caching remote reads

Set `cache_dir` and `cache_max_bytes` in `source_config` to reuse downloads across
passes of the same `DatagoClient`. For example, `"cache_dir": "/scratch/datago"`
and `"cache_max_bytes": 1073741824` give one client a 1 GiB disk budget.

| Source | Cached data | Reads that still go to the source |
| --- | --- | --- |
| DB (HTTP) | Image, mask and latent payloads, keyed by their complete URL | Metadata pages on every pass |
| WebDataset | Complete tar shards, keyed by their complete URL | Shard listings on every pass and incomplete downloads on retry |
| Zarr on S3 | Whole metadata and chunk objects | Partial reads, including shard ranges |

By default every new client starts cold. Keep the remote objects immutable while reusing a
client. For DB payloads and S3 objects, a background writer evicts the least
recently used entries. A busy writer skips new entries. Missing Zarr chunks are
looked up again. DB payload URLs must stay stable across passes for hits. The
query string is part of the key, so a newly signed URL triggers a fresh download.

WebDataset streams samples immediately. A shard enters the cache only after the
archive and HTTP body both finish. Downloads use the remaining space and leave
completed shards in place. A shard that does not fit still streams normally.
Each rank downloads the full shard and filters samples while reading it. With
eight ranks and one client per rank, the same shard can occupy eight local copies.

In this default mode, budget scratch space per client across workers and ranks. Each cached object uses
one file descriptor. The OS releases anonymous files when the last handle closes,
including on abrupt worker exit.

#### Sharing immutable downloads across ranks

For a fixed snapshot, add `"cache_namespace": "images-v12"` alongside
`cache_dir` and `cache_max_bytes` in each rank's `source_config`. Use a
private, trusted directory on **node-local disk** with advisory locking and
atomic rename. Give each node its own cache. NFS and other network filesystems
are unsupported. Set the same byte budget on all ranks sharing a directory.
Shared entries survive client exit.

**Rotate the namespace when data, endpoints or access rights change.** A
cache hit reads the local payload without a remote version or permission
check. Only share within one trust boundary. The namespace identifies the
snapshot, and the key includes the source scope and complete URL or object
path. Zarr array metadata still comes from S3 on every open. WebDataset
bearer-token changes also start a fresh scope.

**Shared cache entries have no payload checksum.** The cache checks file
length, so damage that leaves the size unchanged can silently alter a sample
or cause repeated decode failures and skipped samples. For a temporary
training cache, use a dedicated directory per run and discard it after all
ranks exit. If you suspect corruption, use a fresh namespace to download
the data again.

The budget covers payload bytes across namespaces in `.datago-v1`, including
in-progress reservations. Allow extra space for filesystem overhead, headers
and evicted files still held open by readers. Writers reclaim older entries
under pressure for objects of known size. A shard without a content length
uses only free space and continues streaming if it outgrows the cache.
The first rank to open an idle cache scans the directory and reclaims
abandoned downloads. Other ranks reuse the count. Under pressure, writers
scan all entries again and normally free an extra 5% to reduce scan frequency.
Scans serialize writers and can take time with many small chunks. Concurrent
misses can download the same object twice, but readers only see complete files.

Start the client inside the worker when using multiprocessing. A client already used
in the parent raises an error if read or restarted after `fork`. Use `spawn` to give
workers fresh native thread pools if the parent has run a pipeline.

### Read results and errors

| Outcome | Rust (`try_get_sample`) | Python (`get_sample` / `get_sample_auto_convert`) |
|---|---|---|
| Sample available | `Ok(Some(sample))` | Return the sample |
| Normal exhaustion or explicit stop | `Ok(None)` | Return `None` |
| Fatal source or worker failure | `Err(DatagoError::Source(_))` / `Err(DatagoError::Worker(_))` | Raise `RuntimeError` |
| Read timeout | `Err(DatagoError::Timeout)` | Raise `TimeoutError` |
| Invalid configuration or timeout argument | `Err(DatagoError::Configuration(_))` | Raise `ValueError` |

Unreadable individual images (including decoder panics) and unreadable nested
directories are logged and skipped. An unreadable filesystem root, failed
metadata request/parse, or worker failure ends the pass with an error.
WDS listing errors and shard download/unpacking errors after retries are fatal:
Datago does not silently skip a missing or corrupt shard and drop its samples.
A fatal failure cancels outstanding work and discards queued samples. Concurrent
stop and failure use the first recorded terminal outcome. After a fatal
source/worker error, subsequent reads return `None`; call `start()` explicitly to
begin a new pass. Errors belong to their engine generation and cannot stop a
restarted pass.

Python reads accept a keyword-only `timeout` in seconds (default: 300). Rust callers
can use `try_get_sample_timeout(Duration)` for a per-read timeout. A timeout only
ends that read, including at the default 300-second deadline: retry to keep
reading the same pass, or call `stop()` to cancel it. Zero returns a ready sample
or raises `TimeoutError` immediately if the queue is empty and still open; an
exhausted or stopped stream returns `None`. Cleanup gets a short grace period;
stalled native operations may finish under a background reaper. Python
`KeyboardInterrupt` remains an interrupt rather than a pipeline error.

```python
try:
    while (sample := client.get_sample(timeout=30.0)) is not None:
        process(sample)
finally:
    client.stop()
```

The existing Rust `get_sample()` remains a compatibility wrapper: it logs failures
and returns `None`. Use `try_get_sample()` when failure must be distinguished from
normal exhaustion. Python propagates failures through its existing read methods.

### Unreleased

- `crop_and_resize` now uses one centered Lanczos3 pass for 8- and 16-bit
  images. Crop rounding can change training pixels across all sources.
  Files, DB and WebDataset now premultiply alpha for 16-bit images as they
  already did for 8-bit images. Zarr resizes channels independently.

### Release notes: 2026.12.3

- **Breaking change:** unknown keys inside `source_config` are now rejected at
  startup across all sources (`file`, `db`, `webdataset`, `zarr`) instead of
  being silently ignored. Remove stale or misspelled keys (such as `"shuffle"`
  on WebDataset).
- Support seeded shuffling (`"random_sampling": true, "seed": 42`) across
  `file`, `webdataset`, and `zarr`. Restarting a seeded client with `start()`
  mixes the pass index into the seed for fresh per-epoch orders, and each rank
  mixes its `rank` into the seed. `db` currently rejects `seed` at startup.
  See [Seeded shuffling](#seeded-shuffling).
- Load [multiple Zarr stores](#stream-a-zarr-array) from a directory, S3 prefix,
  or manifest. Set `image_layout` to [apply image transforms](#read-zarr-samples-as-images)
  to Zarr samples.
- Datago now passes decoded pixels directly to Pillow without creating a NumPy view.
  Each PIL image owns its pixels and remains writable.

### Release notes: 2026.12.2

- Read a whole local or S3-backed Zarr array as one NumPy sample by default.
  Set `whole_array` to `false` to stream leading-axis slices.
  See [the Zarr source example](#stream-a-zarr-array).
- Reuse S3 Zarr objects, HTTP payloads, and complete WebDataset shards across passes of one
  client with the [optional local disk cache](#caching-remote-reads). Each new client starts cold.

### Release notes: 2026.12.1

- **Breaking change:** filesystem sample IDs are the plain image path
  (`/data/train/x.jpg`), like the IDs of the other sources. They used to be the
  path as a quoted JSON string (`"/data/train/x.jpg"`); drop any `json.loads`
  applied to them.

### Release notes: 2026.11.1

- **Breaking change:** encoded image conversion now produces an eagerly decoded
  plain PIL `Image`, without the previous lazy file subclasses or their
  `.format`/`.info` metadata contract. Native decoding preserves pixel precision.
- **Breaking change:** PIL conversion rejects multichannel `uint16`/`float32`
  images, including pre-encoded RGB16 PNGs, instead of silently narrowing them.
  Use `image_format="numpy"` to retain precision, or explicitly enable
  `image_config.image_to_rgb8` for 8-bit RGB output.
- **Breaking change:** single-channel NumPy arrays use `(H, W)` rather than
  `(H, W, 1)`. Use `array[..., None]` to restore the singleton channel axis.
- Raw NumPy arrays and memoryviews share immutable Rust pixels and retain their
  allocation after sample destruction or payload reassignment. Copy before
  writing, including through `torch.from_numpy(array.copy())`. PIL images have
  independent writable storage, including 16-bit grayscale.
- File and DB candidate enumeration no longer stops at a fixed multiple of
  `limit`. Failed items are replaced until the successful-delivery limit or true
  source exhaustion. Filesystem rank partitions now cover the complete sorted
  candidate list; shuffle/distributed modes enumerate that list before delivery.
- Metadata-only samples convert missing images to `None`. Invalid image payloads
  still raise conversion errors. `mode` agrees with PIL representability, and
  encoded PNG/JPEG mode inspection does not decode pixel data.
- `image_format` is case-insensitive; configuration failures retain field details.
  Unknown top-level keys are logged and ignored for compatibility. Obsolete
  `prefetch_buffer_size` examples and the temporary stage benchmark were removed.

### Release notes: 2026.10.2

- **Breaking change:** Python `get_sample()` and `get_sample_auto_convert()` now
  raise `RuntimeError` for fatal source/worker failures instead of returning
  `None`. This includes DB outages and WDS shard failures after retries.
- Python `start()` and reads raise `ValueError` for invalid client/source
  configuration; invalid read timeouts also raise `ValueError`.
- Reads raise `TimeoutError` on their deadline (300 seconds by default). The pass
  stays active: retry the read to continue, or call `stop()` to cancel it.
- Rust callers can use `try_get_sample()` / `try_get_sample_timeout()` for typed
  errors. The legacy Rust `get_sample()` still logs errors and returns `None`.
- Low-level Rust source `orchestrate()` functions now return
  `Result<DatagoEngine, DatagoError>`. Use `engine.close()` or drop the engine to
  cancel it; its metadata queue and cancellation token are now internal.

### Release notes: 2026.10.1

- **Breaking change:** reads after end-of-stream or `stop()` return `None` rather
  than silently starting another epoch. Call `start()` explicitly for each new pass.
- DB processing now defaults to `min(CPU count, connection budget, sample limit)`
  in-flight tasks, rather than accidentally serializing when `DATAGO_MAX_TASKS` is
  unset. WDS processing defaults to one task per CPU. `DATAGO_MAX_TASKS=0` retains
  serial processing; explicit overrides retain their existing source-specific caps.
- Python waits release the GIL and check signals; cancellation also covers DB page
  requests and WDS shard listing/downloads. Already-running blocking filesystem
  calls may still outlive shutdown.
- Source builds require `maturin>=1.9.4,<2`. Release builds no longer use
  `panic = "abort"`, allowing worker panics to be reported instead of aborting
  the process.

<details> <summary><strong>Dataroom</strong></summary>

```python
from datago import DatagoClient, initialize_logging
import os
import json

# Respects RUST_LOG=INFO env var for setting log level
# If omitted the logger will be initialized when the client starts.
initialize_logging()

config = {
    "source_config": {
        "sources": os.environ.get("DATAROOM_TEST_SOURCE", ""),
        "page_size": 500,
        "random_sampling": True,
        "rank": 0,
        "world_size": 1,
    },
    "limit": 200,
    "samples_buffer_size": 32,
}

client = DatagoClient(json.dumps(config))

for _ in range(10):
    sample = client.get_sample()
```

`get_sample()` returns wrappers with explicit image conversion methods; see
[Image output](#image-output).

</details><details> <summary><strong>Local files</strong></summary>

To test datago while serving local files (jpg, png, ..), code would look like the following.
See [Seeded shuffling](#seeded-shuffling) for ordering with concurrent workers.

```python
from datago import DatagoClient, initialize_logging
import os
import json

# Can also set the log level directly instead of using RUST_LOG env var
initialize_logging(log_level="warn")

config = {
    "source_type": "file",
    "source_config": {
        "root_path": "myPath",
        "random_sampling": True,
        "seed": 42,
        "rank": 0,  # Optional, distributed workloads are possible
        "world_size": 1,
    },
    "limit": 200,
    "samples_buffer_size": 32,
}

client = DatagoClient(json.dumps(config))

for _ in range(10):
    sample = client.get_sample()
```

</details><details> <summary><strong>[experimental] Webdataset</strong></summary>

Please note that this implementation is very new, and probably has significant limitations still. It has not yet been tested at scale.
Please also note that you can find a better example in /python/benchmark_webdataset.py, which will show how to convert everything to more pythonic types (PIL images).

```python
from datago import DatagoClient, initialize_logging
import os
import json

# Can also set the log level directly instead of using RUST_LOG env var
initialize_logging(log_level="warn")

# URL of the test bucket
bucket = "https://storage.googleapis.com/webdataset/fake-imagenet"
dataset = "/imagenet-train-{000000..001281}.tar"
url = bucket + dataset

client_config = {
    "source_type": "webdataset",
    "source_config": {
        "url": url,
        "random_sampling": True,
        "seed": 42,
        "concurrent_downloads": 8,  # The number of TarballSamples which should be handled concurrently
        "rank": 0,
        "world_size": 1,
    },
    "samples_buffer_size": 64,
    "limit": 1_000_000,  # Dummy example, max number of samples you would like to serve
}

client = DatagoClient(json.dumps(client_config))

for _ in range(10):
    sample = client.get_sample()
```

</details>

### Stream a Zarr array

**Alpha support.** Set `store` to a single Zarr store, a local directory or S3
prefix with immediate `*.zarr` children (including `*.ome.zarr`), or a local
or S3 `.txt` manifest. A manifest lists one store path or `s3://` URI per line.
Relative entries resolve from the manifest’s directory, in the same bucket for an
S3 manifest. For example, `images/a.zarr` in `s3://bucket/train/list.txt` selects
`s3://bucket/train/images/a.zarr`. For a directory or prefix, an array found
directly in the store takes precedence over child stores.

The defaults are `array: "0"` (OME-Zarr level 0) and `whole_array: true`.
Each store yields one read-only NumPy ndarray with its original shape and dtype.
For example, each four-channel image in `/data/images` yields one `(4, height, width)`
sample. Set `array` to another path to select a different array, or `"/"` for a root array.

```python
import json
from datago import DatagoClient

client = DatagoClient(json.dumps({
    "source_type": "zarr",
    "source_config": {"store": "/data/images", "random_sampling": True, "seed": 42},
    "samples_buffer_size": 2,
    "limit": 100,
}))
while (sample := client.get_sample()) is not None:
    print(sample.id, sample.array.shape, sample.array.dtype)
```

For S3, set `store` to a URI such as `s3://my-bucket/data/weather.zarr` and keep
`array` relative to that prefix. Set `AWS_REGION` to the bucket's region. Use
an IAM role or export `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Temporary
credentials also require `AWS_SESSION_TOKEN`. To use a named AWS profile, export
its credentials into the process environment. The reader does not load `AWS_PROFILE`
or shared AWS config files. For an S3-compatible service, set `AWS_ENDPOINT_URL`.
The service-specific `AWS_ENDPOINT_URL_S3` variable is ignored.

A missing chunk (HTTP 404) uses the Zarr fill value. On Amazon S3, grant
`s3:GetObject` and `s3:ListBucket` so that a missing key is distinguishable from
an access denial. After the array opens, an S3 read failure such as HTTP 403 or
a persistent server error ends the pass and raises `RuntimeError` in Python.
A chunk that downloads successfully but fails to decode follows the usual skip policy.

The optional local disk cache retains complete S3 objects. Partial reads, including
shard ranges, go directly to S3. See [Caching remote reads](#caching-remote-reads).

Set `whole_array: false` to stream leading-axis slices. For a
`(time, level, y, x)` array, each slice has shape `(level, y, x)`.

- **Single store.** Whole-array IDs are array paths such as `/0` or `/`.
  Only rank 0 receives the whole array. In slice mode, IDs include the index
  (for example `temperature/42` or `/42`), and ranks split the indices round-robin.
- **Multiple stores.** IDs include the child directory name or manifest entry,
  for example `image.ome.zarr/0` or `image.ome.zarr/0/2`. Discovered stores
  are sorted by name. Manifests keep their line order. Each `rank` gets every
  `world_size`-th store and reads all its selected samples.

Set `random_sampling: true` to shuffle each rank's stores (or slices for a single
array). An optional integer `seed` repeats the enumeration order across passes.
Concurrent loads can finish in a different order.

By default, the converted dictionary exposes the ndarray under `"array"`,
independent of `image_format`.

#### Read Zarr samples as images

Set `image_layout` (`"chw"` or `"hwc"`) in `source_config` to opt into the
shared `image_config` pipeline for crop/resize, RGB8 conversion, and PNG/JPEG
encoding in the workers. Leaving `image_layout` unset keeps ndarray mode
(`sample.array`), even when `image_config` is configured. For example, to read
each channel-first image as a 224 × 224 RGB NumPy array:

```python
client = DatagoClient(json.dumps({
    "source_type": "zarr",
    "source_config": {"store": "/data/images", "image_layout": "chw"},
    "image_config": {
        "crop_and_resize": True, "default_image_size": 224, "downsampling_ratio": 16,
        "min_aspect_ratio": 1.0, "max_aspect_ratio": 1.0, "image_to_rgb8": True,
    },
    "image_format": "numpy", "samples_buffer_size": 2, "limit": 100,
}))
image = client.get_sample_auto_convert()["image"]  # (224, 224, 3)
```

Workers apply transforms after reading the Zarr chunks. Only the transformed
image enters the sample queue.
Access it through `sample.image` or the converted dictionary's `"image"` field.
Single stores, collections and leading-axis slices use the same rules.

The selected sample can be `(H, W)`, `(C, H, W)` (`image_layout: "chw"`), or
`(H, W, C)` (`image_layout: "hwc"`). With `whole_array: true` (the default), a
3D array is interpreted as a single image; set `whole_array: false` for a stack
of `(N, H, W)` grayscale images (especially when `N <= 4`). In slice mode these
shapes apply **after** removing the leading sample axis. For `uint8` and
`uint16`, 1–4 channels map to grayscale, grayscale with alpha, RGB, and RGBA
respectively. `float32` supports RGB and RGBA and expects pixel values in
`[0.0, 1.0]` (out-of-range values clamp when converting to RGB8). Other dtypes
and shapes can be read in the default ndarray mode.

For 8- and 16-bit images, `crop_and_resize` uses a single centered Lanczos3
pass. Crop rounding and pixel values can differ from resize-then-crop.
Files, DB and WebDataset resize with premultiplied alpha. Zarr resizes each
channel independently, including when encoding to PNG. Explicit RGB8 conversion
still composites grayscale-with-alpha and RGBA onto gray **after** resizing.

The reader uses [zarrs](https://zarrs.dev/) for v3 and compatible v2 arrays.
Supported dtypes are bool, 8/16/32/64-bit signed and unsigned integers, and
16/32/64-bit floats. Missing chunks use the array's fill value. Invalid array
metadata fails at startup for a single store. In a collection, unreadable arrays
and samples that fail to decode are logged and skipped, and the pass fails if
zero stores in a non-empty collection can be opened.

In slice mode, when concurrent tasks need the same eligible
compressed chunk, one task decodes it and the others reuse the decoded bytes.
Each active regular, unsharded array can retain up to 16 MiB of decoded chunks
when the rank stride permits reuse and all decoded chunks covering one slice fit
in that budget. Other layouts use direct subset reads. Returned ndarrays stay
valid after cache eviction.

A single `(37, 721, 1440)` float32 sample occupies about 147 MiB. When reading
large slices, lower `DATAGO_MAX_TASKS` to limit concurrent loads and
`samples_buffer_size` to limit queued results. Both use memory in addition to
the decoded-chunk cache.

#### Benchmark Zarr readers

From the checkout, compare Datago with TensorStore, Zarr-Python, and Zarr-Python
using the Rust `zarrs` codec pipeline. The comparison packages are installed
only for the benchmark invocation.

```bash
for chunk_samples in 1 8; do
  uv run --python 3.14 --with tensorstore==0.1.87 --with zarr==3.4.2 --with zarrs==0.2.3 \
    --with typer --with tqdm python/benchmark_zarr.py --num-workers 8 --repeats 5 \
    --chunk-samples "$chunk_samples"
done
```

The script generates a temporary, seeded 64 MiB Zarr v3 array and streams 512
sequential `uint16` slices per reader. The commands above compare one and eight
samples per compressed chunk. Each reader first checks every slice against
the generated values. Timed passes use a warm filesystem cache, reopen the
array, and rotate reader order. Results use the median pass over `--repeats`.
`--num-workers` limits concurrent sample requests; each library uses its
defaults for internal codec and I/O threads. Add `--with matplotlib` to use
`--plot` (see [Python benchmarks](#python-benchmarks)).

The best concurrency depends on the chunk layout. Run `--sweep` to compare
worker counts, then set `DATAGO_MAX_TASKS` in your application. See the
[local Zarr plots](#local-zarr) for examples.

## Process images on the fly

Datago can also process images on the fly, for instance to align different image payloads. This is done by adding an `image_config` to the configuration. The following example shows how to align different image payloads.

Processing can be very CPU heavy, but it will be distributed over all CPU cores wihout requiring multiple python processes. I.e., you can keep a single python process using `get_sample()` on the client and still saturate all CPU cores.

There are three main processing topics that you can choose from:

- crop the images to within an aspect ratio bucket (which is very handy for all Transformer / patch based architectures)
- resize the images (setting here will be related to the square aspect ratio bucket, other buckets will differ of course)
- pre-encode the images to a specific format (jpg, png, ...)

```python
config = {
    "source_type": "file",
    "source_config": {
        "root_path": "myPath",
        "random_sampling": False,  # True if used directly for training
    },
    # Optional pre-processing of the images, placing them in an aspect ratio bucket to preserve as much as possible of the original content
    "image_config": {
        "crop_and_resize": True,  # False to turn it off, or just omit this part of the config
        "default_image_size": 1024,
        "downsampling_ratio": 32,
        "min_aspect_ratio": 0.5,
        "max_aspect_ratio": 2.0,
        "pre_encode_images": False,
    },
    "limit": 200,
    "samples_buffer_size": 32,
}
```

## Match the raw exported buffers with typical python types

Use `sample.image.to_numpy_array()` or `sample.image.to_pil_image()` for a single
image, or `client.get_sample_auto_convert()` for a complete dictionary. See
[Image output](#image-output) for storage, dtype, and lifetime guarantees.

## Logging

We are using the [log](https://docs.rs/log/latest/log/) crate with [env_logger](https://docs.rs/env_logger/latest/env_logger/).
You can set the log level using the RUST_LOG environment variable. E.g. `RUST_LOG=INFO`.

When using the library from Python, `env_logger` will be initialized automatically when creating a `DatagoClient`. There is also a `initialize_logging` function in the `datago` module, which if called before using a client, allows to customize the log level. This only works if RUST_LOG is not set.

## Env variables

There are a couple of env variables which will change the behavior of the library, for settings which felt too low level to be exposed in the config.

- `DATAGO_MAX_TASKS`: maximum in-flight processing tasks, not native thread count.
  Defaults to CPU count for files/WDS and the smaller of CPU count and connection
  budget for DB sources, with source-specific caps. `0` means serial processing.
- `RUST_LOG`: see above, will change the level of logging for the whole library, could be useful for debugging or to report an issue here.
- `DATAGO_MAX_RETRIES`: number of retries for a failed sample load, defaults to 3.

</details><details> <summary><strong>Build it</strong></summary>

## Preamble

Install Rust 1.89 or newer via rustup to build Datago from source.

## [Apple Silicon MacOS only]

If you are using an Apple Silicon Mac OS machine, create a `.cargo/config.toml` file and paste the following:

``` cfg
[target.x86_64-apple-darwin]
rustflags = [
  "-C", "link-arg=-undefined",
  "-C", "link-arg=dynamic_lookup",
]

[target.aarch64-apple-darwin]
rustflags = [
  "-C", "link-arg=-undefined",
  "-C", "link-arg=dynamic_lookup",
]
```

## Code organization

- `client.rs` owns the engine lifecycle, Python signal polling, and cleanup.
- `source.rs` is the seam between front ends and the back end: the `Source` trait a
  front end implements, and `launch`, which wires any source into the same pipeline.
- `generator_*.rs` enumerate the work items of a source and implement `Source` for it;
  `worker_*.rs` prepare individual samples.
- `worker_utils.rs` coordinates bounded concurrency, publication, sample limits, and cancellation.
- `pipeline.rs` records how a pass ended, so a failure is never mistaken for exhaustion.
- `image_payload.rs` owns shared pixels and validates their layout for image access.
- `python_buffer.rs` contains the buffer protocol boundary and its ownership invariants.
- `python_conversion.rs` converts samples into Python dictionaries and propagates errors.
- `config.rs` and `http_client.rs` contain configuration and connection policy.
- `structs.rs` holds pipeline data types and re-exports the original public type paths.

A source only says where samples come from: `enumerate` sends work items from a
feeder thread and returns when there are no more, and `load` prepares one sample
per item. Tasks return prepared samples to the coordinator. Only the coordinator
writes to the output queue, so counting, cancellation, and end-of-stream behavior
are shared by all sources. Encoded bytes and raw pixel layouts are interpreted
separately. Public payload fields remain compatible, with validation before
pixel conversion.

To add a source, implement `Source`, add a `SourceType` variant in `config.rs`,
and dispatch it to `launch` in `client.rs`.

## DB benchmark CLI

Run `cargo run --release -- -h` for the existing DB benchmark options.

### Native filesystem benchmark

Run the filesystem pipeline directly from Rust, including image decoding and
optional preprocessing, without Python conversion:

```bash
cargo run --release --example benchmark_filesystem -- /path/to/images --limit 10000 --num-workers 16
```

Add `--crop-and-resize` for a 1024 × 1024 center crop. `--num-workers` controls
in-flight tasks and defaults to CPU count; `0` means serial processing. The
benchmark uses a 256-sample buffer and requires the requested number of samples.
Image payloads are borrowed when collecting metrics, avoiding a pixel-buffer copy.

The JSON report includes FPS, output MP/s and MB/s, time to the first sample,
and FPS after the first sample (`steady_fps`, or `null` for one sample).
Elapsed time includes construction and startup and excludes cleanup. Compare
repeated release runs with identical options and comparable filesystem cache state.

## Run the rust test suite

From the datago folder

```bash
cargo test
```

## Generate the python package binaries manually

Build a wheel useable locally

```bash
maturin build -i python3.11 --release --target "x86_64-unknown-linux-gnu"
```

Build a wheel which can be uploaded to pypi or related

- either use a manylinux docker image

- or cross compile using zip

```bash
maturin build -i python3.11 --release --target "x86_64-unknown-linux-gnu" --manylinux 2014 --zig
```

then you can `pip install` from `target/wheels`

## Update the pypi release (maintainers)

Create a new tag and a new release in this repo, a new package will be pushed automatically.

</details>

<details> <summary><strong>Benchmarks</strong></summary>

Use the plots as a starting point. To choose a worker count, run the
benchmarks with your own data, transforms and storage.

## Python benchmarks

The [Python scripts](./python/) compare Datago with Torch `ImageFolder`,
the webdataset library, TensorStore and Zarr-Python. The database
benchmark (`benchmark_db.py`) measures Datago alone.

- Set `--limit` for the sample count per loader.
- Use `--num-workers` for a single run or `--sweep` to try powers of two
  up to the CPU count. Workers correspond to in-flight tasks in Datago
  and processes in Torch.
- Use `--output` to name the JSON results and `--plot` to save a chart.
  The default metric is samples per second. For images of different sizes,
  try `--plot-metric megapixels_per_second` to compare output pixel rates.

## Filesystem throughput: Python

Compare NumPy and PIL output with the [native Rust benchmark](#native-filesystem-benchmark)
using the same images, options and filesystem cache state. Python timings
include object creation and progress reporting.

```bash
for format in numpy pil; do
  uv run --group dev python/benchmark_filesystem.py --root-path /path/to/images \
    --limit 2000 --num-workers 8 --image-format "$format" --no-compare-torch --output "fs_$format"
done
```

Add `--crop-and-resize` for square crops. The JSON report includes time to
the first sample (`startup_seconds`) and throughput after it (`steady_fps`).

## Benchmark machine

These plots show a release build on a dual AMD EPYC 7R13 server.
ImageNet and WebDataset include startup. For the full setup and
paired measurements, see [PR #200](https://github.com/Photoroom/datago/pull/200).

## From disk: ImageNet

Both loaders read images from a warm filesystem cache without resizing.

![AMD EPYC 7R13, ImageNet from disk](assets/epyc_in1k.png)

```bash
DATAGO_TEST_FILESYSTEM="$PATH_TO_YOUR_TEST_DATA" uv run --reinstall-package datago \
  --python 3.14 --group dev python/benchmark_filesystem.py --sweep --limit 5000 --plot
```

This benchmark starts Torch workers with `fork` by default. Set `--torch-start-method` to match
your application, since process startup can dominate short runs.

## WebDataset: FakeIN

Both loaders stream shards over HTTP, so throughput depends on network bandwidth.

![AMD EPYC 7R13, FakeIN over HTTP](assets/epyc_wds_fakein.png)

```bash
uv run --group dev python/benchmark_webdataset.py --dataset fakein --sweep \
  --limit 2000 --output fakein --plot
```

## WebDataset: PD12M

The loaders sample different shards of high-resolution photos. Image sizes
can vary between runs, even at the same worker count.

### Original resolution

![AMD EPYC 7R13, PD12M over HTTP](assets/epyc_wds_pd12m.png)

```bash
uv run --group dev python/benchmark_webdataset.py --dataset pd12m --sweep \
  --limit 2000 --output pd12m --plot
```

### Crop and resize

Datago crops and resizes to aspect-ratio buckets of about one megapixel.
The webdataset baseline resizes each image to 1024 × 1024.

![AMD EPYC 7R13, PD12M over HTTP with crop and resize](assets/epyc_wds_pd12m_processing.png)

```bash
uv run --group dev python/benchmark_webdataset.py --dataset pd12m --sweep \
  --limit 2000 --crop-and-resize --output pd12m_resize --plot
```

## Local Zarr

The [Zarr benchmark](#benchmark-zarr-readers) reads slices from a warm
cache. Each point shows the median of five passes.

### One sample per chunk

![Zarr v3 with one sample per chunk](assets/epyc_zarr_chunk1.png)

### Eight samples per chunk

![Zarr v3 with eight samples per chunk](assets/epyc_zarr_chunk8.png)

```bash
for chunk_samples in 1 8; do
  uv run --python 3.14 --with tensorstore==0.1.87 --with zarr==3.4.2 --with zarrs==0.2.3 \
    --with typer --with tqdm --with matplotlib python/benchmark_zarr.py --sweep --repeats 5 \
    --chunk-samples "$chunk_samples" --output "zarr_chunk$chunk_samples" --plot
done
```

</details>


## License

MIT License

Copyright (c) 2025 Photoroom

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
