"""Warm local Zarr v3 reads, one NumPy array per leading-axis index."""

import argparse
import asyncio
import json
import os
import statistics
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tensorstore as ts
import zarr
from datago import DatagoClient

READERS = ("datago", "tensorstore", "zarr", "zarr+zarrs")


async def read_pass(reader, store, count, workers, consume):
    if reader == "datago":
        client = DatagoClient(
            json.dumps(
                {
                    "source_type": "zarr",
                    "source_config": {
                        "store": str(store),
                        "array": "/",
                        "whole_array": False,
                    },
                    "limit": count,
                    "samples_buffer_size": workers,
                }
            )
        )
        try:
            while (sample := client.get_sample()) is not None:
                consume(int(sample.id.removeprefix("/")), sample.array)
        finally:
            client.stop()
        return

    # Each coroutine requests a new index as soon as its last ndarray arrives.
    indices = iter(range(count))

    async def stream(read):
        for i in indices:
            consume(i, await read(i))

    if reader == "tensorstore":
        array = await ts.open(
            {
                "driver": "zarr3",
                "kvstore": {"driver": "file", "path": str(store)},
            },
            open=True,
        )
        await asyncio.gather(
            *(stream(lambda i: array[i].read()) for _ in range(workers))
        )
    else:
        config = {
            "codec_pipeline.path": "zarr.core.codec_pipeline.BatchedCodecPipeline"
        }
        if reader == "zarr+zarrs":
            config = {
                "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
                "codec_pipeline.strict": True,
            }
        with zarr.config.set(config):
            array = await zarr.api.asynchronous.open_array(store=str(store), mode="r")
            await asyncio.gather(*(stream(array.getitem) for _ in range(workers)))


async def benchmark(args, store):
    shape = (args.samples, 256, 256)
    chunks = (args.chunk_samples, 256, 256)
    data = np.random.default_rng(42).integers(0, 4096, shape, dtype=np.uint16)
    zarr.create_array(
        store=str(store),
        data=data,
        chunks=chunks,
        zarr_format=3,
        compressors=[zarr.codecs.ZstdCodec(level=1)],
    )
    os.environ["DATAGO_MAX_TASKS"] = str(args.workers)
    print(f"shape={shape} chunks={chunks} uint16 zstd=1 workers={args.workers}")
    print(
        " ".join(
            f"{p}={version(p)}"
            for p in ("datago", "tensorstore", "zarr", "zarrs", "numpy")
        )
    )
    times = {reader: [] for reader in READERS}
    for run in range(args.repeats + 1):
        offset = run % len(READERS)
        for reader in READERS[offset:] + READERS[:offset]:
            seen = set()

            def consume(i, value):
                if i in seen or not 0 <= i < args.samples:
                    raise ValueError(f"{reader} returned unexpected index {i}")
                seen.add(i)
                if run == 0:
                    np.testing.assert_array_equal(value, data[i], strict=True)

            start = time.perf_counter()
            await read_pass(reader, store, args.samples, args.workers, consume)
            elapsed = time.perf_counter() - start
            if len(seen) != args.samples:
                raise ValueError(
                    f"{reader} delivered {len(seen)} of {args.samples} samples"
                )
            if run:
                times[reader].append(elapsed)

    print("reader         median s   samples/s   decoded MiB/s")
    for reader, runs in times.items():
        seconds = statistics.median(runs)
        print(
            f"{reader:<14} {seconds:8.3f} {args.samples / seconds:11.1f} {data.nbytes / 2**20 / seconds:15.1f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--chunk-samples", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error("all arguments must be positive")
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(benchmark(args, Path(directory) / "data.zarr"))
