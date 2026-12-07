"""Measurement, reporting and plotting shared by the Python benchmarks.

Each benchmark builds its loaders, then hands them to this module: `measure`
times one loader, `run_sweep` repeats a run per worker count, and `report`
prints, saves and optionally plots the results. Results are nested as
``{workers: {loader: metrics}}`` so every benchmark writes the same JSON and
draws the same plot.
"""

import json
import multiprocessing
import os
import time
from collections.abc import Callable, Iterable
from enum import Enum
from typing import Annotated, Any

import numpy as np
import typer
from PIL import Image
from tqdm import tqdm

IMAGE_CONFIG = {
    "crop_and_resize": True,
    "default_image_size": 1024,
    "downsampling_ratio": 32,
    "min_aspect_ratio": 0.5,
    "max_aspect_ratio": 2.0,
    "pre_encode_images": False,
}


class Metric(str, Enum):
    fps = "fps"
    steady_fps = "steady_fps"
    megapixels_per_second = "megapixels_per_second"
    bandwidth_mbps = "bandwidth_mbps"


METRIC_LABELS = {
    Metric.fps: "Samples per second",
    Metric.steady_fps: "Samples per second after the first",
    Metric.megapixels_per_second: "Megapixels per second",
    Metric.bandwidth_mbps: "Decoded MB per second",
}

# Options every benchmark accepts. Defaults are set by each benchmark.
Limit = Annotated[
    int, typer.Option(min=1, help="Samples to read per loader and worker count")
]
NumWorkers = Annotated[
    int,
    typer.Option(
        min=0, help="Datago in-flight tasks (DATAGO_MAX_TASKS) and baseline workers"
    ),
]
Sweep = Annotated[
    bool,
    typer.Option(help="Run every power of two up to the CPU count, not --num-workers"),
]
Output = Annotated[
    str, typer.Option(help="Path prefix of the JSON results and of the plot")
]
Plot = Annotated[bool, typer.Option(help="Save a PNG plot of the results")]
PlotMetric = Annotated[Metric, typer.Option(help="Metric drawn by --plot")]
StartMethod = Annotated[
    str,
    typer.Option(
        help="How Torch starts its workers: 'fork' (fast startup), 'forkserver' or 'spawn'"
    ),
]


def measure(
    name: str,
    open_loader: Callable[[], Iterable[Any]],
    limit: int,
    metrics: Callable[[Any], tuple[int, int]],
) -> tuple[dict[str, Any], Any]:
    """Read `limit` samples and return their metrics and the last sample.

    Timing starts before `open_loader` so construction and worker startup count,
    and stops after the last sample, before cleanup. `metrics` returns the
    spatial pixels and materialized bytes of one sample.
    """
    start = time.perf_counter()
    first_sample = None
    count = pixels = nbytes = 0
    last = None
    for sample in tqdm(
        open_loader(), desc=name, total=limit, dynamic_ncols=True, leave=False
    ):
        if first_sample is None:
            first_sample = time.perf_counter()
        sample_pixels, sample_bytes = metrics(sample)
        pixels += sample_pixels
        nbytes += sample_bytes
        last = sample
        count += 1
        if count == limit:
            break
    end = time.perf_counter()
    if count != limit:
        raise RuntimeError(f"{name} delivered {count} of {limit} samples")
    assert first_sample is not None
    result = summarize(count, end - start, first_sample - start, pixels, nbytes)
    result["steady_fps"] = (count - 1) / (end - first_sample) if count > 1 else None
    return result, last


def summarize(
    count: int, elapsed: float, startup: float | None, pixels: int, nbytes: int
) -> dict[str, Any]:
    """Throughput of one timed pass, in the shape every benchmark reports."""
    return {
        "count": count,
        "elapsed_seconds": elapsed,
        "startup_seconds": startup,
        "fps": count / elapsed,
        "steady_fps": None,
        "pixels": pixels,
        "bytes": nbytes,
        "megapixels_per_second": pixels / elapsed / 1e6,
        "bandwidth_mbps": nbytes / elapsed / 1e6,
    }


def image_metrics(image: Any) -> tuple[int, int]:
    """Spatial pixels and materialized bytes of a PIL image or an ndarray.

    Pixels count positions (width * height); channels and bit depth only count
    toward bytes.
    """
    # torchvision's ImageFolder yields (image, target) pairs.
    if isinstance(image, (tuple, list)):
        image = image[0]
    if isinstance(image, np.ndarray):
        height, width = image.shape[:2]
        return int(width * height), int(image.nbytes)
    itemsize = (
        2 if image.mode.startswith("I;16") else 4 if image.mode in ("I", "F") else 1
    )
    pixels = image.width * image.height
    return pixels, pixels * len(image.getbands()) * itemsize


def worker_counts(num_workers: int | None, sweep: bool) -> list[int | None]:
    """`[num_workers]`, or every power of two up to the CPU count.

    `None` leaves Datago's task limit at the source's default.
    """
    if not sweep:
        return [num_workers]
    cpus = os.cpu_count() or 16
    return [1 << i for i in range(cpus.bit_length()) if 1 << i <= cpus]


def check_start_method(method: str) -> str:
    if method not in multiprocessing.get_all_start_methods():
        raise typer.BadParameter(f"start method {method!r} is not available here")
    return method


def run_sweep(
    workers: list[int | None], run: Callable[[Any], dict[str, dict[str, Any]]]
) -> dict[Any, dict[str, dict[str, Any]]]:
    """Call `run` once per worker count, with Datago's task limit set to match.

    Results are keyed by worker count, or by "default" for `None`.
    """
    results: dict[Any, dict[str, dict[str, Any]]] = {}
    for count in workers:
        # Datago reads its task limit from the environment, not its config.
        if count is None:
            os.environ.pop("DATAGO_MAX_TASKS", None)
        else:
            os.environ["DATAGO_MAX_TASKS"] = str(count)
        key = "default" if count is None else count
        results[key] = run(count)
        for loader, result in results[key].items():
            print(_result_line(loader, key, result))
    return results


def report(
    results: dict[Any, dict[str, dict[str, Any]]],
    output: str,
    title: str,
    plot: bool,
    metric: Metric,
) -> None:
    """Print a summary table, save the results as JSON and optionally plot them."""
    print(f"\n{title}")
    for workers, loaders in results.items():
        for loader, result in loaders.items():
            print(_result_line(loader, workers, result))
    with open(f"{output}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output}.json")
    if plot:
        plot_results(results, metric, title, f"{output}.png")
        print(f"Plot saved to {output}.png")


def _result_line(loader: str, workers: Any, result: dict[str, Any]) -> str:
    def number(key: str, spec: str, unit: str = "") -> str:
        value = result.get(key)
        if value is None:
            return "-".rjust(len(format(0.0, spec) + unit))
        return format(value, spec) + unit

    return (
        f"{loader:<12} workers {workers:>4} | FPS {number('fps', '9.1f')}"
        f" | steady {number('steady_fps', '9.1f')}"
        f" | startup {number('startup_seconds', '6.3f', 's')}"
        f" | MP/s {number('megapixels_per_second', '8.1f')}"
        f" | MB/s {number('bandwidth_mbps', '8.1f')}"
    )


def save_preview(image: Any, path: str) -> None:
    """Save a sample image as an 8-bit PNG, to check the payload decodes."""
    # Going through an array checks PIL and zero-copy NumPy payloads alike.
    array = np.asarray(image)
    if array.dtype != np.uint8:
        # Scale wider dtypes to an 8-bit preview; the sample itself is unchanged.
        if np.issubdtype(array.dtype, np.floating):
            array = np.clip(array, 0.0, 1.0) * 255.0
        else:
            array = array.astype(np.float64) / np.iinfo(array.dtype).max * 255.0
        array = np.rint(array).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    Image.fromarray(array).save(path)


# Categorical slots in a fixed, colorblind-checked order: a loader keeps its
# color across plots because Datago always runs first.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
SURFACE, TEXT, TEXT_SECONDARY, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"


def plot_results(
    results: dict[Any, dict[str, dict[str, Any]]],
    metric: Metric,
    title: str,
    path: str,
) -> None:
    """Draw `metric` per loader: lines over worker counts, or bars for one count."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    workers = sorted(results)
    loaders = list(dict.fromkeys(name for w in workers for name in results[w]))
    assert len(loaders) <= len(SERIES_COLORS), "fold extra loaders before plotting"
    colors = dict(zip(loaders, SERIES_COLORS))
    single = len(workers) == 1

    # Bars stay thin: the figure grows with their number instead.
    height = 1.4 + 0.5 * len(loaders) if single else 4.5
    fig, ax = plt.subplots(figsize=(8, height), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    (ax.xaxis if single else ax.yaxis).set_major_formatter(FuncFormatter(_compact))
    ax.grid(axis="x" if single else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    if single:
        values = [results[workers[0]][name][metric.value] or 0 for name in loaders]
        _plot_bars(ax, loaders, values, [colors[name] for name in loaders])
        subtitle = f"{METRIC_LABELS[metric]}, {workers[0]} workers"
    else:
        series = {
            name: [
                (w, results[w][name][metric.value])
                for w in workers
                if results[w].get(name, {}).get(metric.value) is not None
            ]
            for name in loaders
        }
        _plot_lines(ax, series, colors, workers)
        subtitle = METRIC_LABELS[metric]

    ax.annotate(
        title,
        (0, 1),
        xytext=(0, 30),
        xycoords="axes fraction",
        textcoords="offset points",
        color=TEXT,
        fontsize=12,
        fontweight="semibold",
    )
    ax.annotate(
        subtitle,
        (0, 1),
        xytext=(0, 14),
        xycoords="axes fraction",
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _plot_bars(ax: Any, names: list[str], values: list[float], colors: list[str]):
    bars = ax.barh(names, values, height=0.45, color=colors)
    ax.invert_yaxis()
    ax.bar_label(
        bars, labels=[_compact(v) for v in values], padding=4, color=TEXT, fontsize=9
    )
    ax.set_xlim(left=0, right=max(values) * 1.15)
    ax.tick_params(axis="y", labelcolor=TEXT, labelsize=10)


def _plot_lines(
    ax: Any,
    series: dict[str, list[tuple[int, float]]],
    colors: dict[str, str],
    workers: list[int],
):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    for name, points in series.items():
        xs, ys = zip(*points)
        ax.plot(
            xs,
            ys,
            color=colors[name],
            linewidth=1.5,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
    top = max(y for points in series.values() for _, y in points)
    ax.set_ylim(bottom=0, top=top * 1.1)

    # Label each line's last value unless it would collide with another label.
    placed: list[float] = []
    for name, points in series.items():
        x, y = points[-1]
        if all(abs(y - other) >= 0.05 * top for other in placed):
            ax.annotate(
                _compact(y),
                (x, y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=TEXT,
                fontsize=9,
            )
            placed.append(y)

    if all(w > 0 and w & (w - 1) == 0 for w in workers):
        ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(workers))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Workers", color=TEXT_SECONDARY, fontsize=9)
    ax.margins(x=0.08)

    # Plain keys: the white marker ring would make a short line look dashed.
    handles = [
        Line2D([], [], color=colors[name], linewidth=1.5, marker="o", markersize=5)
        for name in series
    ]
    legend = ax.legend(
        handles,
        list(series),
        loc="lower right",
        bbox_to_anchor=(1, 1.0),
        ncols=len(series),
        frameon=False,
        fontsize=9,
        handlelength=1.6,
        borderaxespad=0.6,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)


def _compact(value: float, _position: Any = None) -> str:
    """Clean tick and label numbers: 950, 1,250 or 12K."""
    if value >= 10_000:
        return f"{value / 1000:,.0f}K"
    return f"{value:,.0f}" if value >= 100 else f"{value:,.3g}"
