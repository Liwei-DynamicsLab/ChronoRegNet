"""Redraw the selected three-panel Stage1 input-scale figure from frozen CSV data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import shutil
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE / "visualization" / "source_data.csv"
PALETTE = PACKAGE / "visualization" / "palette.json"
SOURCE_SHA256 = "1463b6c0dd03eac4f7bc3cc3aa4645d48c00d1e34468469279e85293acbb58e0"
PALETTE_SHA256 = "8e01e73aba58b54db232d4e145a0b6474166a52814b28d37be24f5a3bd6437f5"
SIZES = (60, 600, 6000, 10000)
METHODS = ("ClockVAE", "Tempo", "Cyclum", "CYCLOPS")
COLOR_KEYS = {"ClockVAE": "C1", "Tempo": "C5", "Cyclum": "C3", "CYCLOPS": "C4"}
MARKERS = {"ClockVAE": "o", "Tempo": "s", "Cyclum": "^", "CYCLOPS": "D"}
REQUIRED_NUMBERS = (
    "circular_mae_h",
    "circular_mae_h_ci_low",
    "circular_mae_h_ci_high",
    "wall_time_seconds",
    "peak_process_tree_rss_gib",
)
PROVENANCE_COLUMNS = (
    "method_input_sha256",
    "evaluation_truth_sha256",
    "method_manifest_sha256",
    "evaluation_manifest_sha256",
    "resource_profile_sha256",
    "metrics_sha256",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual}")


def read_inputs() -> tuple[dict[str, dict[int, dict[str, str]]], dict[str, str], str]:
    verify_file(SOURCE, SOURCE_SHA256)
    verify_file(PALETTE, PALETTE_SHA256)
    palette_data = json.loads(PALETTE.read_text(encoding="utf-8"))
    colors = palette_data["palette"]
    version = palette_data["palette_version"]
    if not isinstance(version, str) or not all(
        isinstance(colors.get(key), str) for key in COLOR_KEYS.values()
    ):
        raise ValueError("The frozen palette lacks a version or method colors")

    with SOURCE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 16:
        raise ValueError(f"Expected 16 method-by-size rows, found {len(rows)}")

    grid: dict[str, dict[int, dict[str, str]]] = {method: {} for method in METHODS}
    cohort_hashes: dict[int, tuple[str, str]] = {}
    for row in rows:
        method = row["method"]
        if method not in grid:
            raise ValueError(f"Unexpected method: {method}")
        size_float = float(row["n_cells"])
        size = int(size_float)
        if size_float != size or size not in SIZES or size in grid[method]:
            raise ValueError(f"Invalid or duplicated input size: {method}, {row['n_cells']}")
        if row["run_mode"] != "fit plus inference":
            raise ValueError(f"Unexpected run mode: {method}, {size}")
        for name in REQUIRED_NUMBERS:
            value = float(row[name])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {name}: {method}, {size}")
        mae = float(row["circular_mae_h"])
        low = float(row["circular_mae_h_ci_low"])
        high = float(row["circular_mae_h_ci_high"])
        if not (0 <= low <= mae <= high <= 12):
            raise ValueError(f"Invalid circular MAE interval: {method}, {size}")
        if float(row["wall_time_seconds"]) <= 0 or float(row["peak_process_tree_rss_gib"]) <= 0:
            raise ValueError(f"Non-positive resource value: {method}, {size}")
        for name in PROVENANCE_COLUMNS:
            value = row[name]
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"Invalid {name}: {method}, {size}")
        identity = (row["method_input_sha256"], row["evaluation_truth_sha256"])
        if size in cohort_hashes and cohort_hashes[size] != identity:
            raise ValueError(f"Input/truth hashes differ between methods at N={size}")
        cohort_hashes[size] = identity
        grid[method][size] = row
    if any(set(grid[method]) != set(SIZES) for method in METHODS):
        raise ValueError("The 4-by-4 method-by-size grid is incomplete")
    return grid, colors, version


def configure_axis(axis, title: str) -> None:
    axis.set_facecolor("white")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(direction="out", length=3, width=0.8, pad=3)
    axis.set_xscale("log")
    axis.set_xlim(min(SIZES) * 0.8, max(SIZES) * 1.25)
    axis.set_xticks(SIZES, ["60", "600", "6k", "10k"])
    axis.set_xlabel("Input cells")
    axis.set_title(title, loc="left", fontweight="bold")


def plot_figure(grid, colors, output: Path) -> tuple[list[str], str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {
        "font.family": "Arial",
        "font.size": 8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.linewidth": 0.8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
        figure.subplots_adjust(top=0.72, bottom=0.24, left=0.09, right=0.99, wspace=0.52)
        labels = ("a", "b", "c")
        titles = ("Phase recovery", "End-to-end time", "Host memory")
        for axis, label, title in zip(axes, labels, titles):
            configure_axis(axis, title)
            axis.text(
                -0.18, 1.08, label, transform=axis.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="left",
            )
        axes[0].set_ylabel("Circular MAE (h; lower is better)")
        axes[1].set_yscale("log")
        axes[1].set_ylabel("Wall time (s; log scale)")
        axes[2].set_ylabel("Peak process RSS (GiB)")

        handles = []
        for method in METHODS:
            rows = [grid[method][size] for size in SIZES]
            color = colors[COLOR_KEYS[method]]
            marker = MARKERS[method]
            mae = [float(row["circular_mae_h"]) for row in rows]
            ci_low = [value - float(row["circular_mae_h_ci_low"]) for value, row in zip(mae, rows)]
            ci_high = [float(row["circular_mae_h_ci_high"]) - value for value, row in zip(mae, rows)]
            errorbar = axes[0].errorbar(
                SIZES, mae, yerr=[ci_low, ci_high], color=color, marker=marker,
                markersize=4, linewidth=1.5, capsize=2, label=method, zorder=3,
            )
            handles.append(errorbar.lines[0])
            for axis, column in (
                (axes[1], "wall_time_seconds"),
                (axes[2], "peak_process_tree_rss_gib"),
            ):
                axis.plot(
                    SIZES, [float(row[column]) for row in rows],
                    color=color, marker=marker, markersize=4,
                    linewidth=1.4, label=method, zorder=3,
                )
        axes[0].set_ylim(bottom=0)
        axes[2].set_ylim(bottom=0)
        figure.legend(
            handles, METHODS, loc="upper center", ncol=4, frameon=False,
            bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.1,
        )
        names = []
        for extension in ("svg", "png", "pdf"):
            name = f"checkpoint_figure.{extension}"
            figure.savefig(output / name, dpi=300, facecolor="white", bbox_inches="tight")
            names.append(name)
        plt.close(figure)
    return names, matplotlib.__version__


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def render(output: Path) -> Path:
    grid, colors, palette_version = read_inputs()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    try:
        import matplotlib

        matplotlib.use("Agg")
        importlib.import_module("matplotlib.pyplot")
        from PIL import Image, __version__ as pillow_version
    except ImportError as exc:
        raise RuntimeError("Figure rendering requires Matplotlib and Pillow") from exc
    output.mkdir(parents=True, exist_ok=False)
    visualization = output / "visualization"
    visualization.mkdir()
    for source in (SOURCE, PALETTE, Path(__file__).resolve()):
        shutil.copy2(source, visualization / source.name)
    names, matplotlib_version = plot_figure(grid, colors, visualization)

    with Image.open(visualization / "checkpoint_figure.png") as image:
        dimensions = list(image.size)
        dpi = list(image.info.get("dpi", ()))
        background = list(image.convert("RGB").getpixel((0, 0)))
    machine_pass = bool(
        len(names) == 3 and all((visualization / name).stat().st_size > 0 for name in names)
        and len(dpi) == 2 and all(abs(value - 300) < 1 for value in dpi)
        and background == [255, 255, 255]
    )
    manifest = {
        "schema_version": 1,
        "technical_status": "PASS" if machine_pass else "FAIL",
        "selection_status": "AUTHOR_SELECTED_FIGURE_S2",
        "claim": "Circular phase error, fit-plus-inference time, and peak host memory across four input sizes.",
        "decision": (
            "Use the three-panel figure and its new 16-row source table for Figure S2."
            if machine_pass else "Do not use this redraw; machine QA failed."
        ),
        "panels": ["phase recovery", "end-to-end time", "host memory"],
        "methods": list(METHODS),
        "input_cells": list(SIZES),
        "source_data": {"path": "source_data.csv", "bytes": (visualization / "source_data.csv").stat().st_size, "sha256": SOURCE_SHA256, "rows": 16},
        "palette": {"path": "palette.json", "sha256": PALETTE_SHA256, "version": palette_version},
        "render_code": {"path": "render_figure.py", "sha256": sha256(visualization / "render_figure.py")},
        "outputs": {name: {"bytes": (visualization / name).stat().st_size, "sha256": sha256(visualization / name)} for name in names},
        "parameters": {
            "dpi": 300,
            "figure_inches": [7.2, 2.75],
            "clockvae_training_seed": 42,
            "clockvae_sample_zt_supervision_weight": 0.3,
            "cohort_selection_key": 2026,
            "accuracy_interval": "95% cell-type-by-sampled-ZT stratified percentile bootstrap; 1000 draws; seed 2026; cell sampling only",
            "wall_time_scope": "fit plus inference",
            "wall_time_axis": "logarithmic",
            "plotting_library": {"matplotlib": matplotlib_version, "Pillow": pillow_version},
        },
        "qualification": "ClockVAE uses sample-ZT supervision, a protocol exception to the historical method-input boundary; its four rows are independent refits, whereas the other 12 rows are unchanged historical results. One nested development-cohort family and one ClockVAE training seed; transductive, not external generalization or an input/hardware-matched speed ranking.",
        "omitted_panel": "Circular correlation is retained in the source CSV and omitted by author selection.",
        "provenance": "Per-run input, truth, method, evaluation, resource, and metric SHA-256 values remain in each CSV row.",
    }
    write_json(visualization / "figure_manifest.json", manifest)
    write_json(visualization / "visual_qa_report.json", {
        "machine_status": "PASS" if machine_pass else "FAIL",
        "manual_status": "PENDING_VISUAL_INSPECTION",
        "png_pixels": dimensions,
        "png_dpi": dpi,
        "background_rgb": background,
        "checks": ["frozen source SHA-256", "frozen palette SHA-256", "complete 4-by-4 grid", "finite plotted values", "aligned cohort hashes", "nonempty vector/raster exports"],
    })
    decision = (
        "Status: PASS for machine checks; author selected the three-panel source and results. "
        "Visual inspection of this redraw is recorded separately.\n"
        if machine_pass else "Status: FAIL for machine checks. Do not use this redraw.\n"
    )
    (visualization / "decision.md").write_text(
        "# Figure S2 input-scale redraw\n\n" + decision, encoding="utf-8"
    )
    if not machine_pass:
        raise ValueError(f"Rendered figure failed machine QA: {visualization}")
    return visualization


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="A new output directory; existing paths are refused")
    args = parser.parse_args()
    print(render(args.output))


if __name__ == "__main__":
    main()
