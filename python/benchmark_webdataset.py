"""Stream WebDataset shards over HTTP with Datago and the webdataset library."""

import os
from enum import Enum
from functools import partial

import typer
from benchmark_utils import (
    IMAGE_CONFIG,
    Limit,
    Metric,
    NumWorkers,
    Output,
    Plot,
    PlotMetric,
    StartMethod,
    Sweep,
    check_start_method,
    image_metrics,
    measure,
    report,
    run_sweep,
    save_preview,
    worker_counts,
)
from dataset import DatagoIterDataset


class Dataset(str, Enum):
    pd12m = "pd12m"
    fakein = "fakein"


# PD12M holds high-resolution photos, FakeIN low-resolution ImageNet-like images.
URLS = {
    Dataset.pd12m: "https://huggingface.co/datasets/sayakpaul/pd12m-full/resolve/main/{00155..02480}.tar",
    Dataset.fakein: "https://storage.googleapis.com/webdataset/fake-imagenet/imagenet-train-{000000..001281}.tar",
}
DATASET_NAMES = {Dataset.pd12m: "PD12M", Dataset.fakein: "FakeIN"}
IMAGE_KEYS = ("jpg", "png")


# DataLoader workers pickle these unless they are forked: keep them module-level.
def _passthrough(batch):
    return batch


def _resize_images(sample, resize):
    for key in IMAGE_KEYS:
        if key in sample:
            sample[key] = resize(sample[key])
    return sample


def _wds_metrics(sample):
    return image_metrics(next(sample[key] for key in IMAGE_KEYS if key in sample))


def main(
    dataset: Dataset = typer.Option(
        Dataset.pd12m, case_sensitive=False, help="Shards to stream"
    ),
    limit: Limit = 1000,
    num_workers: NumWorkers = 8,
    sweep: Sweep = False,
    num_downloads: int = typer.Option(32, help="Concurrent shard downloads"),
    crop_and_resize: bool = typer.Option(
        False, help="Resize the images on the fly in both loaders"
    ),
    compare_wds: bool = typer.Option(True, help="Also time the webdataset library"),
    torch_start_method: StartMethod = "fork",
    output: Output = "benchmark_webdataset",
    plot: Plot = False,
    plot_metric: PlotMetric = Metric.fps,
):
    check_start_method(torch_start_method)
    if compare_wds:
        import torchvision  # noqa: F401  Import Torch before any timing starts.
        import webdataset  # noqa: F401
    datago_config = {
        "source_type": "webdataset",
        "source_config": {
            "url": URLS[dataset],
            "random_sampling": True,
            "seed": 42,
            "concurrent_downloads": num_downloads,
            "auth_token": os.environ.get("HF_TOKEN", ""),
        },
        "samples_buffer_size": 256,
        "limit": limit,
    }
    if crop_and_resize:
        datago_config["image_config"] = IMAGE_CONFIG

    def open_wds(workers):
        from torch.utils.data import DataLoader
        from torchvision import transforms
        from webdataset import WebDataset

        wds = WebDataset(URLS[dataset], shardshuffle=False).shuffle(256).decode("pil")
        if crop_and_resize:
            size = IMAGE_CONFIG["default_image_size"]
            resize = transforms.Resize(
                (size, size), interpolation=transforms.InterpolationMode.LANCZOS
            )
            wds = wds.map(partial(_resize_images, resize=resize))
        loader = DataLoader(
            wds,
            batch_size=1,
            num_workers=workers,
            prefetch_factor=8 if workers > 0 else None,
            collate_fn=_passthrough,
            multiprocessing_context=torch_start_method if workers > 0 else None,
        )
        return (item for batch in loader for item in batch)

    def run(workers):
        results = {}
        results["datago"], last = measure(
            "datago",
            lambda: DatagoIterDataset(datago_config, return_python_types=True),
            limit,
            lambda sample: image_metrics(sample["image"]),
        )
        save_preview(last["image"], "benchmark_last_image.png")
        if compare_wds:
            results["webdataset"], _ = measure(
                "webdataset", lambda: open_wds(workers), limit, _wds_metrics
            )
        return results

    print(f"Reading {limit} samples per loader from {URLS[dataset]}")
    results = run_sweep(worker_counts(num_workers, sweep), run)
    title = f"WebDataset ({DATASET_NAMES[dataset]}): Datago vs webdataset"
    if crop_and_resize:
        title += ", crop and resize"
    report(results, output, title, plot, plot_metric)


if __name__ == "__main__":
    typer.run(main)
