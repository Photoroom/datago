"""Warm local Zarr v3 reads, one NumPy array per leading-axis index."""

import asyncio
import json
import statistics
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tensorstore as ts
import typer
import zarr
from benchmark_utils import (
    Limit,
    Metric,
    NumWorkers,
    Output,
    Plot,
    PlotMetric,
    Sweep,
    report,
    run_sweep,
    summarize,
    worker_counts,
)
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


async def compare_readers(store, data, workers, repeats):
    """Median pass per reader; the untimed first pass checks every sample."""
    count = len(data)
    times = {reader: [] for reader in READERS}
    for run in range(repeats + 1):
        # Rotate the order so that no reader always runs on a colder cache.
        offset = run % len(READERS)
        for reader in READERS[offset:] + READERS[:offset]:
            seen = set()

            def consume(i, value):
                if i in seen or not 0 <= i < count:
                    raise ValueError(f"{reader} returned unexpected index {i}")
                seen.add(i)
                if run == 0:
                    np.testing.assert_array_equal(value, data[i], strict=True)

            start = time.perf_counter()
            await read_pass(reader, store, count, workers, consume)
            elapsed = time.perf_counter() - start
            if len(seen) != count:
                raise ValueError(f"{reader} delivered {len(seen)} of {count} samples")
            if run:
                times[reader].append(elapsed)
    pixels = count * data.shape[1] * data.shape[2]
    return {
        reader: summarize(count, statistics.median(runs), None, pixels, data.nbytes)
        for reader, runs in times.items()
    }


def main(
    limit: Limit = 512,
    num_workers: NumWorkers = 4,
    sweep: Sweep = False,
    chunk_samples: int = typer.Option(1, min=1, help="Samples per compressed chunk"),
    repeats: int = typer.Option(3, min=1, help="Timed passes per reader"),
    output: Output = "benchmark_zarr",
    plot: Plot = False,
    plot_metric: PlotMetric = Metric.fps,
):
    if num_workers < 1:
        raise typer.BadParameter("--num-workers must be positive for Zarr readers")
    shape = (limit, 256, 256)
    chunks = (chunk_samples, 256, 256)
    data = np.random.default_rng(42).integers(0, 4096, shape, dtype=np.uint16)
    print(f"shape={shape} chunks={chunks} uint16 zstd=1 repeats={repeats}")
    print(
        " ".join(
            f"{p}={version(p)}"
            for p in ("datago", "tensorstore", "zarr", "zarrs", "numpy")
        )
    )
    with tempfile.TemporaryDirectory() as directory:
        store = Path(directory) / "data.zarr"
        zarr.create_array(
            store=str(store),
            data=data,
            chunks=chunks,
            zarr_format=3,
            compressors=[zarr.codecs.ZstdCodec(level=1)],
        )
        results = run_sweep(
            worker_counts(num_workers, sweep),
            lambda workers: asyncio.run(compare_readers(store, data, workers, repeats)),
        )
    report(
        results,
        output,
        f"Local Zarr v3: {chunk_samples} sample(s) per chunk, median of {repeats}",
        plot,
        plot_metric,
    )


if __name__ == "__main__":
    typer.run(main)
