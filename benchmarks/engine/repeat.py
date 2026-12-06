"""Alternate two release Datago builds on a directory of 50,000 ImageNet JPEGs.

Build each revision with the same Python and Cargo release settings. Put each
libdatago.so under the name datago.so in its own directory, then pass those
directories as --baseline and --candidate. Run with the Python used to build
both extensions. Each pass starts a fresh interpreter.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def measure(args):
    import datago
    import numpy as np
    from PIL import Image

    # Initialize the Python image libraries before starting the timer.
    np.empty(1)
    Image.new("RGB", (1, 1))
    config = {
        "source_type": "file",
        "source_config": {"root_path": str(args.images)},
        "image_format": "numpy",
        "limit": args.count,
        "samples_buffer_size": 32,
    }
    if args.resize:
        config["image_config"] = {
            "crop_and_resize": True,
            "default_image_size": 224,
            "downsampling_ratio": 16,
            "min_aspect_ratio": 1,
            "max_aspect_ratio": 1,
            "pre_encode_images": False,
            "encode_format": "png",
        }

    start = time.perf_counter()
    client = datago.DatagoClient(json.dumps(config))
    client.start()
    count = pixels = 0
    while (sample := client.get_sample_auto_convert(timeout=90)) is not None:
        count += 1
        height, width = sample["image"].shape[:2]
        pixels += height * width
    elapsed = time.perf_counter() - start
    client.stop()
    if count != args.count:
        raise ValueError(f"expected {args.count} images, received {count}")
    return {"count": count, "pixels": pixels, "images_per_second": count / elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--resize", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or args.count < 1 or args.workers < 0:
        parser.error("repeats and count must be positive, and workers must be nonnegative")
    if not args.images.is_dir():
        parser.error(f"image directory does not exist: {args.images}")
    if args.child:
        print(json.dumps(measure(args)))
        return
    if not (args.baseline and args.candidate):
        parser.error("two build directories are required")
    pair = [("baseline", args.baseline), ("candidate", args.candidate)]
    gains = []
    cmd = [sys.executable, __file__, *sys.argv[1:], "--child"]
    expected = None
    for run in range(-1, args.repeats):
        rates = {}
        for label, directory in (pair if run % 2 == 0 else reversed(pair)):
            if not (directory / "datago.so").is_file():
                raise FileNotFoundError(directory / "datago.so")
            env = {
                **os.environ,
                "PYTHONPATH": str(directory.resolve()),
                "DATAGO_MAX_TASKS": str(args.workers),
                "OPENBLAS_NUM_THREADS": "1",
            }
            result = subprocess.check_output(cmd, env=env, text=True)
            row = json.loads(result.splitlines()[-1])
            if expected is None:
                expected = row["pixels"]
            if row["pixels"] != expected:
                raise ValueError("the two passes returned different pixel counts")
            rates[label] = row["images_per_second"]
            print(json.dumps(dict(row, run=run, build=label)), flush=True)
        if run >= 0:
            gains.append(100 * (rates["candidate"] / rates["baseline"] - 1))
    print(f"Median paired throughput change {statistics.median(gains):+.2f}%")


if __name__ == "__main__":
    main()
