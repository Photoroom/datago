"""Warm local Zarr reads and end-to-end crop/resize throughput at the Python API."""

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
from PIL import Image, ImageOps
from zarr.api.asynchronous import open_array as open_zarr
from zarr.codecs import ZstdCodec

from benchmark_zarr import READERS, codec_config
from datago import DatagoClient

GEOMETRIES = {"448x672-224": (448, 672, 224), "2048x2048-512": (2048, 2048, 512)}


def transform(chw, size, method=Image.Resampling.LANCZOS):
    rgb = Image.merge("RGB", tuple(Image.fromarray(plane) for plane in chw))
    image = ImageOps.fit(rgb, (size, size), method=method)
    return np.asarray(image)


def native_box_view(array, size):
    height, width = array.shape[-2:]
    left = (width - height) // 2
    crop = array[..., left : left + height]
    factor = height // size
    factors = (1,) * (array.rank - 2) + (factor, factor)
    downsampled = ts.downsample(crop, factors, method="mean")
    axes = list(range(array.rank))
    return downsampled.transpose([*axes[:-3], *axes[-2:], axes[-3]])


def expected_box(chw, size):
    channels, height, width = chw.shape
    left = (width - height) // 2
    factor = height // size
    blocks = chw[:, :, left : left + height].reshape(
        channels, size, factor, size, factor
    )
    return blocks.mean(axis=(2, 4)).round().astype(np.uint8).transpose(1, 2, 0)


def fixture(root, count, collection, height, width):
    # Smooth bands plus noise exercise both the image filter and compression.
    rng = np.random.default_rng(42)
    data = rng.integers(32, size=(count, 3, height, width), dtype=np.uint8)
    y, x = np.ogrid[:height, :width]
    for c in range(3):
        data[:, c] += ((x // 3 + y // 2 + 57 * c) % 224).astype(np.uint8)

    def write(path, array, chunks):
        zarr.create_array(
            store=str(path),
            data=array,
            chunks=chunks,
            zarr_format=3,
            compressors=[ZstdCodec(level=1)],
        )

    if collection:
        for i, frame in enumerate(data):
            write(root / f"{i}.zarr", frame, frame.shape)
    else:
        write(root, data, (1, *data.shape[1:]))
    return data


def datago_pass(root, count, workers, collection, resize, size, consume):
    source_config = {
        "store": str(root),
        "array": "/",
        "whole_array": collection,
    }
    config = {
        "source_type": "zarr",
        "source_config": source_config,
        "image_format": "numpy",
        "samples_buffer_size": workers,
        "limit": count,
    }
    if resize:
        source_config["image_layout"] = "chw"
        config["image_config"] = {
            "crop_and_resize": True,
            "default_image_size": size,
            "downsampling_ratio": 16,
            "min_aspect_ratio": 1.0,
            "max_aspect_ratio": 1.0,
            "image_to_rgb8": True,
        }
    client = DatagoClient(json.dumps(config))
    try:
        while (sample := client.get_sample_auto_convert()) is not None:
            index = sample["id"].removesuffix(".zarr").removeprefix("/")
            consume(int(index), sample["image" if resize else "array"])
    finally:
        client.stop()


async def reference_pass(
    reader, root, count, workers, collection, workload, size, consume
):
    context = ts.Context() if reader.startswith("tensorstore") else None
    native = reader == "tensorstore-native"

    async def open_array(path):
        if context is not None:
            array = await ts.open(
                {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(path)}},
                open=True,
                context=context,
            )
            return native_box_view(array, size) if native else array
        return await open_zarr(store=str(path), mode="r")

    # Open a stack once. For collections, include discovery and open each array
    # inside its worker, sharing one TensorStore context across all opens.
    if collection:
        entries = iter((int(path.stem), path) for path in sorted(root.glob("*.zarr")))
        stack = None
    else:
        entries = iter((i, root) for i in range(count))
        stack = await open_array(root)

    async def worker():
        for i, path in entries:
            array = stack if stack is not None else await open_array(path)
            selection = Ellipsis if collection else i
            if context is not None:
                pixels = await array[selection].read()
            else:
                pixels = await array.getitem(selection)
            if workload != "raw" and not native:
                method = (
                    Image.Resampling.BOX
                    if workload == "box"
                    else Image.Resampling.LANCZOS
                )
                pixels = await asyncio.to_thread(transform, pixels, size, method)
            consume(i, pixels)

    await asyncio.gather(*(worker() for _ in range(workers)))


async def benchmark(args, root):
    collection = args.layout == "collection"
    height, width, size = GEOMETRIES[args.geometry]
    data = fixture(root, args.samples, collection, height, width)
    expected_images = [transform(frame, size) for frame in data]
    os.environ["DATAGO_MAX_TASKS"] = str(args.workers)
    print(
        f"{args.layout}: {args.samples} CHW RGB frames, {height}x{width} -> {size}x{size}, {args.workers} in flight"
    )
    print(
        " ".join(
            f"{p}={version(p)}"
            for p in ("tensorstore", "zarr", "zarrs", "pillow", "numpy")
        )
    )
    print("workload  reader         median s  images/s   min–max s")
    for workload in ("raw", "lanczos", "box"):
        readers = (
            ("tensorstore", "tensorstore-native") if workload == "box" else READERS
        )
        times = {reader: [] for reader in readers}
        # Differential validation is outside timed passes. Report the difference
        # between Lanczos implementations in 8-bit channel values.
        abs_sum = 0
        max_error = 0
        for run in range(args.repeats + 1):
            offset = run % len(readers)
            for reader in readers[offset:] + readers[:offset]:
                seen = set()

                def consume(i, value):
                    nonlocal abs_sum, max_error
                    if i in seen or not 0 <= i < args.samples:
                        raise ValueError(f"{reader} returned unexpected sample {i}")
                    seen.add(i)
                    if run:
                        return
                    if workload == "box":
                        expected = expected_box(data[i], size)
                        if reader == "tensorstore-native":
                            np.testing.assert_array_equal(value, expected, strict=True)
                        else:
                            # Pillow rounds intermediate values in its separable filter.
                            assert (
                                value.shape == expected.shape
                                and value.dtype == expected.dtype
                            )
                            assert np.abs(value.astype(np.int16) - expected).max() <= 1
                    elif workload == "lanczos" and reader == "datago":
                        assert (
                            value.shape == (size, size, 3) and value.dtype == np.uint8
                        )
                        diff = np.abs(value.astype(np.int16) - expected_images[i])
                        if diff.mean() > 1:
                            raise ValueError(
                                f"mean absolute error exceeds 1 for sample {i}"
                            )
                        abs_sum += int(diff.sum())
                        max_error = max(max_error, int(diff.max()))
                    else:
                        expected = (
                            expected_images[i] if workload == "lanczos" else data[i]
                        )
                        np.testing.assert_array_equal(value, expected, strict=True)

                start = time.perf_counter()
                if reader == "datago":
                    datago_pass(
                        root,
                        args.samples,
                        args.workers,
                        collection,
                        workload == "lanczos",
                        size,
                        consume,
                    )
                else:
                    with zarr.config.set(codec_config(reader)):
                        await reference_pass(
                            reader,
                            root,
                            args.samples,
                            args.workers,
                            collection,
                            workload,
                            size,
                            consume,
                        )
                elapsed = time.perf_counter() - start
                if len(seen) != args.samples:
                    raise ValueError(f"{reader} returned {len(seen)} samples")
                if run:
                    times[reader].append(elapsed)
        for reader, runs in times.items():
            sec = statistics.median(runs)
            print(
                f"{workload:8}  {reader:18}  {sec:8.3f}  "
                f"{args.samples / sec:8.1f}   {min(runs):.3f}–{max(runs):.3f}"
            )
        if workload == "lanczos":
            print(
                f"Datago vs Pillow: mean abs error {abs_sum / (args.samples * size**2 * 3):.4f}, max {max_error}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=GEOMETRIES, default="448x672-224")
    parser.add_argument("--layout", choices=["stack", "collection"], default="stack")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if min(args.samples, args.workers, args.repeats) < 1:
        parser.error("samples, workers and repeats must be positive")
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(benchmark(args, Path(directory)))
