"""Read images from a local directory with Datago and a Torch DataLoader."""

import os
from enum import Enum

import numpy as np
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


class ImageFormat(str, Enum):
    pil = "pil"
    numpy = "numpy"


FORMAT_NAMES = {ImageFormat.pil: "PIL", ImageFormat.numpy: "NumPy"}


# DataLoader workers pickle these unless they are forked: keep them module-level.
def _passthrough(batch):
    return batch


def _to_numpy(image):
    return np.asarray(image)


def main(
    root_path: str = typer.Option(
        os.getenv("DATAGO_TEST_FILESYSTEM", ""), help="Directory of images to read"
    ),
    limit: Limit = 2000,
    num_workers: NumWorkers = os.cpu_count() or 1,
    sweep: Sweep = False,
    crop_and_resize: bool = typer.Option(
        False, help="Resize and center-crop to 1024 x 1024 in both loaders"
    ),
    image_format: ImageFormat = typer.Option(
        ImageFormat.pil, case_sensitive=False, help="Image type both loaders return"
    ),
    compare_torch: bool = typer.Option(True, help="Also time a Torch DataLoader"),
    torch_start_method: StartMethod = "fork",
    output: Output = "benchmark_filesystem",
    plot: Plot = False,
    plot_metric: PlotMetric = Metric.fps,
):
    check_start_method(torch_start_method)
    if compare_torch:
        import torchvision  # noqa: F401  Import Torch before any timing starts.
    datago_config = {
        "source_type": "file",
        "source_config": {"root_path": root_path, "rank": 0, "world_size": 1},
        "samples_buffer_size": 256,
        "limit": limit,
        "image_format": image_format.value,
    }
    if crop_and_resize:
        # Square output, so that both loaders produce the same pixels.
        datago_config["image_config"] = {
            **IMAGE_CONFIG,
            "min_aspect_ratio": 1.0,
            "max_aspect_ratio": 1.0,
        }

    def open_torch(workers):
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms

        steps = []
        if crop_and_resize:
            size = IMAGE_CONFIG["default_image_size"]
            steps += [
                transforms.Resize(
                    size, interpolation=transforms.InterpolationMode.LANCZOS
                ),
                transforms.CenterCrop((size, size)),
            ]
        if image_format is ImageFormat.numpy:
            steps.append(_to_numpy)
        dataset = datasets.ImageFolder(
            root=root_path,
            transform=transforms.Compose(steps) if steps else None,
            allow_empty=True,
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=workers,
            collate_fn=_passthrough,
            # Python 3.14 defaults to forkserver, whose workers each import
            # Torch again: startup would dominate a short benchmark.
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
        if compare_torch:
            results["torch"], _ = measure(
                "torch", lambda: open_torch(workers), limit, image_metrics
            )
        return results

    results = run_sweep(worker_counts(num_workers, sweep), run)
    title = f"Filesystem: Datago vs Torch, {FORMAT_NAMES[image_format]} output"
    if crop_and_resize:
        title += ", crop and resize"
    report(results, output, title, plot, plot_metric)


if __name__ == "__main__":
    typer.run(main)
