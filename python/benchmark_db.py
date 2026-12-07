"""Read samples from a Dataroom database with Datago.

Needs DATAROOM_API_URL and DATAROOM_API_KEY in the environment.
"""

from typing import Annotated

import typer
from benchmark_utils import (
    IMAGE_CONFIG,
    Limit,
    Metric,
    Output,
    Plot,
    PlotMetric,
    Sweep,
    image_metrics,
    measure,
    report,
    run_sweep,
    save_preview,
    worker_counts,
)
from dataset import DatagoIterDataset


def _sample_metrics(sample):
    image = sample.get("image")
    return (0, 0) if image is None else image_metrics(image)


def main(
    source: str = typer.Option("DATAGO_TEST_SOURCE", help="Dataroom source to read"),
    limit: Limit = 2000,
    num_workers: Annotated[
        int | None,
        typer.Option(
            min=0,
            help="Datago in-flight tasks; by default the CPU count capped by connections",
        ),
    ] = None,
    sweep: Sweep = False,
    crop_and_resize: bool = typer.Option(True, help="Crop and resize the images"),
    encode_images: bool = typer.Option(True, help="Re-encode the images"),
    require_images: bool = typer.Option(True, help="Request the original images"),
    require_embeddings: bool = typer.Option(False, help="Request embeddings"),
    test_masks: bool = typer.Option(True, help="Request segmentation masks"),
    output: Output = "benchmark_db",
    plot: Plot = False,
    plot_metric: PlotMetric = Metric.fps,
):
    datago_config = {
        "source_type": "db",
        "source_config": {
            "page_size": 512,
            "sources": source,
            "require_images": require_images,
            "require_embeddings": require_embeddings,
            "has_masks": "segmentation_mask" if test_masks else "",
            "rank": 0,
            "world_size": 1,
        },
        "samples_buffer_size": 64,
        "limit": limit,
    }
    if crop_and_resize or encode_images:
        datago_config["image_config"] = {
            **IMAGE_CONFIG,
            # Images can be re-encoded without being resized.
            "crop_and_resize": crop_and_resize,
            "pre_encode_images": encode_images,
        }

    def run(_workers):
        result, last = measure(
            "datago",
            lambda: DatagoIterDataset(datago_config, return_python_types=True),
            limit,
            _sample_metrics,
        )
        if last.get("image") is not None:
            save_preview(last["image"], "benchmark_last_image.png")
        return {"datago": result}

    results = run_sweep(worker_counts(num_workers, sweep), run)
    report(results, output, f"Dataroom ({source}): Datago", plot, plot_metric)


if __name__ == "__main__":
    typer.run(main)
