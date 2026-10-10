"""Create a provisional, publication-style visual evidence bundle for Stage1 methods."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from benchmark_core import require_new_directory, sha256_file, write_json


METHOD_PALETTE_KEYS = {
    "ClockVAE": "C1",
    "Tempo": "C5",
    "CYCLOPS": "C3",
    "CYCLOPS-reimplementation": "C3",
    "Cyclum": "C2",
}


def _parse_entries(entries: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError("Each --evaluation entry must be METHOD=PATH")
        method, raw_path = entry.split("=", 1)
        if not method or method in result:
            raise ValueError("Each method label must be unique")
        result[method] = Path(raw_path).resolve(strict=True)
    if not result:
        raise ValueError("At least one evaluation directory is required")
    return result


def _method_color(method: str, palette: dict[str, object]) -> str:
    colors = palette.get("palette")
    if not isinstance(colors, dict):
        raise ValueError("palette.json is missing its palette color map")
    key = METHOD_PALETTE_KEYS.get(method, "gray_dark")
    color = colors.get(key)
    if not isinstance(color, str):
        raise ValueError(f"palette.json is missing required color {key} for {method}")
    return color


def build(entries: dict[str, Path], output: Path, palette: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    palette = palette.resolve(strict=True)
    with palette.open("r", encoding="utf-8") as handle:
        palette_data = json.load(handle)
    output = require_new_directory(output)
    aggregate: list[dict[str, str]] = []
    primary: list[dict[str, object]] = []
    input_hashes: dict[str, dict[str, str]] = {}
    for method, directory in entries.items():
        source = directory / "source_data.csv"
        metrics = directory / "metrics.json"
        groups = directory / "metrics_by_group.csv"
        if not source.is_file() or not metrics.is_file() or not groups.is_file():
            raise FileNotFoundError(f"Incomplete evaluation directory for {method}: {directory}")
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                aggregate.append({"method": method, **row})
        result = json.loads(metrics.read_text(encoding="utf-8"))
        primary.append({"method": method, **result["primary"]})
        input_hashes[method] = {"source_data.csv": sha256_file(source), "metrics.json": sha256_file(metrics), "metrics_by_group.csv": sha256_file(groups)}

    with (output / "source_data.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["method", "row_id", "cell_type_id", "sample_zt", "true_phase_rad", "true_h", "pred_phase_rad", "pred_h", "circular_error_h", "kappa"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(aggregate)
    write_json(output / "summary_metrics.json", {"methods": primary})

    methods = list(entries)
    n_columns = 1 if len(methods) == 1 else 2
    n_rows = math.ceil(len(methods) / n_columns)
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(3.8 * n_columns, 3.5 * n_rows + 0.45),
        constrained_layout=True,
        squeeze=False,
    )
    flat_axes = list(axes.flat)
    method_colors = {method: _method_color(method, palette_data) for method in methods}
    figure.patch.set_facecolor("white")
    for axis in flat_axes:
        axis.set_facecolor("white")
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(direction="out", labelsize=7)
    for axis, method in zip(flat_axes, methods):
        data = [row for row in aggregate if row["method"] == method]
        axis.scatter([float(row["true_h"]) for row in data], [float(row["pred_h"]) for row in data], s=3, alpha=0.35, color=method_colors[method], linewidths=0)
        axis.plot([0, 24], [0, 24], color=_method_color("unmapped", palette_data), linewidth=0.7, linestyle="--")
        axis.set(xlim=(0, 24), ylim=(0, 24), xticks=[0, 6, 12, 18, 24], yticks=[0, 6, 12, 18, 24])
        if len(methods) > 1:
            axis.set_title(method)
        axis.set_xlabel("True phase (h)", fontsize=8)
        axis.set_ylabel("Predicted phase (h)", fontsize=8)
    for axis in flat_axes[len(methods):]:
        axis.axis("off")
    figure.suptitle(
        f"{methods[0]} Stage1 baseline" if len(methods) == 1 else "Stage1 phase recovery benchmark",
        fontsize=10,
        fontweight="bold",
    )
    for extension in ("svg", "png", "pdf"):
        figure.savefig(output / f"checkpoint_figure.{extension}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)

    png = output / "checkpoint_figure.png"
    write_json(
        output / "figure_manifest.json",
        {
            "technical_status": "PASS",
            "scientific_status": "PROVISIONAL",
            "claim": "The figure displays circular-phase recovery for each evaluated method on the v31 development cohort.",
            "decision": "No method-ranking or stage-transition claim is authorized until prespecified replicate runs and visual QA are complete.",
            "plotting_code": str(Path(__file__).resolve()),
            "plotting_code_sha256": sha256_file(Path(__file__).resolve()),
            "palette": {"path": str(palette), "sha256": sha256_file(palette), "version": palette_data["palette_version"]},
            "inputs": input_hashes,
            "outputs": {name: sha256_file(output / name) for name in ("checkpoint_figure.svg", "checkpoint_figure.png", "checkpoint_figure.pdf", "source_data.csv", "summary_metrics.json")},
            "parameters": {
                "dpi": 300,
                "method_colors": method_colors,
                "layout": {"rows": n_rows, "columns": n_columns},
            },
        },
    )
    write_json(
        output / "visual_qa_report.json",
        {
            "technical_status": "PASS",
            "png_exists": png.is_file(),
            "png_bytes": png.stat().st_size,
            "dpi": 300,
            "white_background": True,
            "language": "English",
            "manual_review_status": "PENDING",
            "limitation": "One run per method is insufficient for a final replicate-based benchmark decision.",
        },
    )
    (output / "decision.md").write_text(
        "# Provisional Stage1 benchmark visualization\n\n"
        "Technical visualization status: PASS. Scientific decision: PROVISIONAL. "
        "This single-run development figure must not be used to select a model or advance a formal stage.\n",
        encoding="utf-8",
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", action="append", required=True, help="METHOD=EVALUATION_DIRECTORY; repeat per method")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--palette", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(_parse_entries(args.evaluation), args.output, args.palette)


if __name__ == "__main__":
    main()
