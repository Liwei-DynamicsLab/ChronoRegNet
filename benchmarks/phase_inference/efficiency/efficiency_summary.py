"""Summarize the v31 four-method input-scale benchmark into an evidence bundle.

This script reads completed no-overwrite method/evaluation/resource directories.
It never launches a method and refuses to summarize an incomplete 16-job grid.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT))

from benchmark_core import registered_sha256, require_new_directory, sha256_file, write_json  # noqa: E402
from run_scalability import DEFAULT_SIZES, DISPLAY_METHODS, parse_sizes  # noqa: E402


METHOD_COLORS = {
    "ClockVAE": "C1",
    "Tempo": "C5",
    "Cyclum": "C3",
    "CYCLOPS": "C4",
}
METHOD_MARKERS = {
    "ClockVAE": "o",
    "Tempo": "s",
    "Cyclum": "^",
    "CYCLOPS": "D",
}
PRIMARY_COLUMNS = (
    "circular_mae_h",
    "circular_rmse_h",
    "circular_medae_h",
    "circular_correlation",
    "phase_coverage_entropy_24bin",
    "circular_mae_h_ci_low",
    "circular_mae_h_ci_high",
)


def _load_json(path: Path) -> dict[str, Any]:
    path = path.resolve(strict=True)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _required_pass(record: dict[str, Any], path: Path) -> None:
    if record.get("technical_status") != "PASS":
        raise ValueError(f"technical PASS required: {path}")


def _numeric(value: object, name: str, path: Path) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"finite numeric {name} required: {path}")
    return float(value)


def _optional_numeric(value: object, name: str, path: Path) -> float | None:
    if value is None:
        return None
    return _numeric(value, name, path)


def _metric_or_none(value: object, name: str, path: Path) -> float | None:
    """Keep undefined secondary circular statistics as missing, not as a failed run."""
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"numeric {name} required: {path}")
    return float(value) if math.isfinite(value) else None


def collect_completed_runs(run_root: Path, sizes: tuple[int, ...]) -> tuple[list[dict[str, object]], dict[str, dict[str, str]]]:
    """Load the complete fixed 4x4 benchmark grid and validate input-level alignment."""
    run_root = run_root.resolve(strict=True)
    records: list[dict[str, object]] = []
    input_hashes: dict[str, dict[str, str]] = {}
    verified_files: dict[Path, str] = {}

    def verify(record: dict[str, Any], base: Path, name: str | None = None) -> str:
        expected = registered_sha256(record.get("sha256"))
        path = Path(name if name is not None else record["path"])
        path = (base / path).resolve(strict=True) if not path.is_absolute() else path.resolve(strict=True)
        if path not in verified_files:
            verified_files[path] = sha256_file(path)
        if verified_files[path] != expected:
            raise ValueError(f"Registered run content changed: {path}")
        return expected

    for size in sizes:
        cohort_identity = None
        for slug, display_name, run_mode in DISPLAY_METHODS:
            run = run_root / f"N{size:05d}" / slug
            profile_dir = Path(f"{run}.resource")
            method_manifest_path = run / "method_manifest.json"
            evaluation_dir = run / "evaluation"
            evaluation_manifest_path = evaluation_dir / "evaluation_manifest.json"
            metrics_path = evaluation_dir / "metrics.json"
            profile_path = profile_dir / "resource_profile.json"
            for path in (method_manifest_path, evaluation_manifest_path, metrics_path, profile_path):
                path.resolve(strict=True)

            method_manifest = _load_json(method_manifest_path)
            evaluation_manifest = _load_json(evaluation_manifest_path)
            profile = _load_json(profile_path)
            metrics = _load_json(metrics_path)
            _required_pass(method_manifest, method_manifest_path)
            _required_pass(evaluation_manifest, evaluation_manifest_path)
            _required_pass(profile, profile_path)
            primary = metrics.get("primary")
            if not isinstance(primary, dict):
                raise ValueError(f"primary metrics are missing: {metrics_path}")
            if metrics.get("method") != display_name:
                raise ValueError(
                    f"evaluation display label must be {display_name}: {metrics_path}"
                )
            if _numeric(primary.get("n_cells"), "n_cells", metrics_path) != size:
                raise ValueError(f"evaluation cell count does not match N={size}: {metrics_path}")

            method_input = method_manifest.get("inputs", {}).get("method_input", {})
            evaluation_truth = evaluation_manifest.get("truth", {})
            if not isinstance(method_input, dict) or not isinstance(evaluation_truth, dict):
                raise ValueError(f"input lineage is incomplete: {run}")
            method_input_hash = verify(method_input, run)
            truth_hash = verify(evaluation_truth, evaluation_dir)
            identity = (method_input_hash, truth_hash)
            if cohort_identity is not None and identity != cohort_identity:
                raise ValueError(f"Methods at N={size} use different input or truth content")
            cohort_identity = identity
            prediction_hash = verify(method_manifest.get("outputs", {}).get("predictions.csv", {}), run, "predictions.csv")
            if verify(evaluation_manifest.get("prediction", {}), evaluation_dir) != prediction_hash:
                raise ValueError(f"Method and evaluated predictions differ: {run}")
            for name in ("metrics.json", "source_data.csv", "metrics_by_group.csv"):
                verify(evaluation_manifest.get("outputs", {}).get(name, {}), evaluation_dir, name)

            profile_n = profile.get("wall_time_seconds")
            row: dict[str, object] = {
                "method": display_name,
                "method_slug": slug,
                "run_mode": (
                    "frozen-checkpoint inference"
                    if run_mode == "frozen_checkpoint_inference"
                    else "fit plus inference"
                ),
                "n_cells": size,
                "wall_time_seconds": _numeric(profile_n, "wall_time_seconds", profile_path),
                "peak_process_tree_rss_gib": (
                    _optional_numeric(
                        profile.get("peak_process_tree_rss_bytes"),
                        "peak_process_tree_rss_bytes",
                        profile_path,
                    )
                ),
                "peak_process_tree_cpu_percent": _optional_numeric(
                    profile.get("peak_process_tree_cpu_percent"),
                    "peak_process_tree_cpu_percent",
                    profile_path,
                ) if profile.get("cpu_sampling_scope") == "sampled_process_tree_persistent_handles_v2" else None,
                "resource_cpu_status": profile.get("cpu_status", "LEGACY_SAMPLING_UNVERIFIED") if profile.get("cpu_sampling_scope") == "sampled_process_tree_persistent_handles_v2" else "LEGACY_SAMPLING_UNVERIFIED",
                "legacy_cpu_percent": profile.get("peak_process_tree_cpu_percent") if profile.get("cpu_sampling_scope") != "sampled_process_tree_persistent_handles_v2" else None,
                "peak_process_tree_gpu_memory_mib": _optional_numeric(
                    profile.get("peak_process_tree_gpu_memory_mib"),
                    "peak_process_tree_gpu_memory_mib",
                    profile_path,
                ) if profile.get("gpu_memory_scope") == "sampled_process_tree_only_v2" else None,
                "resource_gpu_status": profile.get("gpu_memory_status", "UNKNOWN") if profile.get("gpu_memory_scope") == "sampled_process_tree_only_v2" else "LEGACY_ATTRIBUTION_UNVERIFIED",
                "legacy_gpu_memory_mib": profile.get("peak_process_tree_gpu_memory_mib") if profile.get("gpu_memory_scope") != "sampled_process_tree_only_v2" else None,
                "peak_device_gpu_utilization_percent": _optional_numeric(
                    profile.get("peak_device_gpu_utilization_percent"),
                    "peak_device_gpu_utilization_percent",
                    profile_path,
                ),
                "resource_cpu_ram_status": str(profile.get("cpu_ram_status", "UNKNOWN")),
                "method_input_sha256": method_input_hash,
                "evaluation_truth_sha256": truth_hash,
                "method_manifest_sha256": sha256_file(method_manifest_path),
                "evaluation_manifest_sha256": sha256_file(evaluation_manifest_path),
                "resource_profile_sha256": sha256_file(profile_path),
                "metrics_sha256": sha256_file(metrics_path),
            }
            rss_bytes = row["peak_process_tree_rss_gib"]
            row["peak_process_tree_rss_gib"] = (
                None if rss_bytes is None else float(rss_bytes) / 1024**3
            )
            for column in PRIMARY_COLUMNS:
                row[column] = (
                    _metric_or_none(primary.get(column), column, metrics_path)
                    if column == "circular_correlation"
                    else _numeric(primary.get(column), column, metrics_path)
                )
            records.append(row)
            input_hashes[f"N{size:05d}/{slug}"] = {
                "method_manifest.json": row["method_manifest_sha256"],
                "evaluation_manifest.json": row["evaluation_manifest_sha256"],
                "metrics.json": row["metrics_sha256"],
                "resource_profile.json": row["resource_profile_sha256"],
            }
    return records, input_hashes


def _load_palette(path: Path) -> tuple[dict[str, str], str]:
    data = _load_json(path)
    palette = data.get("palette")
    version = data.get("palette_version")
    if not isinstance(palette, dict) or not isinstance(version, str):
        raise ValueError("palette.json lacks palette_version or palette")
    colors = {key: value for key, value in palette.items() if isinstance(key, str) and isinstance(value, str)}
    for key in set(METHOD_COLORS.values()) | {"gray_dark", "gray_light"}:
        if key not in colors:
            raise ValueError(f"palette.json lacks required color {key}")
    return colors, version


def _style_matplotlib() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.linewidth": 0.8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _ordered(records: list[dict[str, object]], method: str) -> list[dict[str, object]]:
    return sorted((row for row in records if row["method"] == method), key=lambda row: int(row["n_cells"]))


def _decorate_axis(axis: Any) -> None:
    axis.set_facecolor("white")
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(direction="out", length=3, width=0.8, pad=3)


def _set_size_axis(axis: Any, sizes: tuple[int, ...]) -> None:
    axis.set_xscale("log")
    axis.set_xlim(min(sizes) * 0.8, max(sizes) * 1.25)
    axis.set_xticks(sizes)
    axis.set_xticklabels([f"{size // 1000}k" if size >= 1000 else str(size) for size in sizes])
    axis.set_xlabel("Input cells")


def _plot_accuracy(axis: Any, records: list[dict[str, object]], sizes: tuple[int, ...], colors: dict[str, str]) -> list[Any]:
    handles: list[Any] = []
    for _, display_name, _ in DISPLAY_METHODS:
        rows = _ordered(records, display_name)
        x = [int(row["n_cells"]) for row in rows]
        y = [float(row["circular_mae_h"]) for row in rows]
        lower = [value - float(row["circular_mae_h_ci_low"]) for value, row in zip(y, rows)]
        upper = [float(row["circular_mae_h_ci_high"]) - value for value, row in zip(y, rows)]
        handle = axis.errorbar(
            x,
            y,
            yerr=[lower, upper],
            color=colors[METHOD_COLORS[display_name]],
            marker=METHOD_MARKERS[display_name],
            markersize=4,
            linewidth=1.5,
            capsize=2,
            label=display_name,
            zorder=3,
        )
        handles.append(handle.lines[0])
    _decorate_axis(axis)
    _set_size_axis(axis, sizes)
    axis.set_ylim(bottom=0)
    axis.set_ylabel("Circular MAE (h; lower is better)")
    axis.set_title("Phase recovery", loc="left", fontweight="bold")
    return handles


def _plot_circular_correlation(
    axis: Any,
    records: list[dict[str, object]],
    sizes: tuple[int, ...],
    colors: dict[str, str],
) -> list[Any]:
    handles: list[Any] = []
    for _, display_name, _ in DISPLAY_METHODS:
        rows = _ordered(records, display_name)
        x = [int(row["n_cells"]) for row in rows]
        y = [
            math.nan
            if row["circular_correlation"] is None
            else float(row["circular_correlation"])
            for row in rows
        ]
        handle = axis.plot(
            x,
            y,
            color=colors[METHOD_COLORS[display_name]],
            marker=METHOD_MARKERS[display_name],
            markersize=4,
            linewidth=1.5,
            label=display_name,
            zorder=3,
        )[0]
        handles.append(handle)
    _decorate_axis(axis)
    _set_size_axis(axis, sizes)
    axis.set_ylim(-1.0, 1.0)
    axis.set_ylabel("Circular correlation (rho)")
    axis.set_title("Phase concordance", loc="left", fontweight="bold")
    return handles


def _plot_resource(
    axis: Any,
    records: list[dict[str, object]],
    sizes: tuple[int, ...],
    colors: dict[str, str],
    column: str,
    ylabel: str,
    title: str,
    log_scale: bool = False,
) -> list[Any]:
    handles: list[Any] = []
    for _, display_name, _ in DISPLAY_METHODS:
        rows = _ordered(records, display_name)
        x = [int(row["n_cells"]) for row in rows]
        y = [row[column] for row in rows]
        finite = [
            index
            for index, value in enumerate(y)
            if isinstance(value, (int, float))
            and math.isfinite(float(value))
            and (not log_scale or float(value) > 0)
        ]
        handle = axis.plot(
            x,
            [float(value) if index in finite else math.nan for index, value in enumerate(y)],
            color=colors[METHOD_COLORS[display_name]],
            marker=METHOD_MARKERS[display_name],
            markersize=4,
            linewidth=1.4,
            label=display_name,
            zorder=3,
        )[0]
        handles.append(handle)
    _decorate_axis(axis)
    _set_size_axis(axis, sizes)
    if log_scale:
        axis.set_yscale("log")
    elif not any(isinstance(row[column], (int, float)) and math.isfinite(row[column]) for row in records):
        axis.set_ylim(0, 1)
        axis.set_yticks([])
        axis.text(.5, .5, "NA: no verified measurements", ha="center", va="center", transform=axis.transAxes)
    else:
        axis.set_ylim(bottom=0)
    axis.set_ylabel(ylabel)
    axis.set_title(title, loc="left", fontweight="bold")
    return handles


def _panel_label(axis: Any, label: str) -> None:
    axis.text(
        -0.18,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _legend(figure: Any, handles: list[Any], ncol: int = 4) -> None:
    labels = [display_name for _, display_name, _ in DISPLAY_METHODS]
    if len(handles) != len(labels):
        raise ValueError("Legend handles do not match the prespecified method order")
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=ncol,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.6,
        columnspacing=1.1,
    )


def _save_figure(figure: Any, directory: Path, stem: str) -> list[str]:
    names: list[str] = []
    for extension in ("svg", "png", "pdf"):
        name = f"{stem}.{extension}"
        figure.savefig(directory / name, dpi=300, facecolor="white", bbox_inches="tight")
        names.append(name)
    return names


def _render_figures(
    records: list[dict[str, object]],
    visualization: Path,
    sizes: tuple[int, ...],
    colors: dict[str, str],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style_matplotlib()
    outputs: list[str] = []
    panel_specs = (
        ("phase_recovery_mae", "a", _plot_accuracy),
        ("phase_concordance", "b", _plot_circular_correlation),
        (
            "wall_time",
            "c",
            lambda axis, values, input_sizes, palette: _plot_resource(
                axis,
                values,
                input_sizes,
                palette,
                "wall_time_seconds",
                "Wall time (s; log scale)",
                "End-to-end time",
                log_scale=True,
            ),
        ),
        (
            "peak_host_rss",
            "d",
            lambda axis, values, input_sizes, palette: _plot_resource(
                axis,
                values,
                input_sizes,
                palette,
                "peak_process_tree_rss_gib",
                "Peak process RSS (GiB)",
                "Host memory",
            ),
        ),
    )

    checkpoint, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    checkpoint.subplots_adjust(top=0.82, bottom=0.12, left=0.11, right=0.98, hspace=0.78, wspace=0.42)
    legend_handles: list[Any] = []
    for axis, (_, label, renderer) in zip(axes.flat, panel_specs):
        handles = renderer(axis, records, sizes, colors)
        if not legend_handles:
            legend_handles = handles
        _panel_label(axis, label)
    _legend(checkpoint, legend_handles)
    outputs.extend(_save_figure(checkpoint, visualization, "checkpoint_figure"))
    plt.close(checkpoint)

    for stem, label, renderer in panel_specs:
        figure, axis = plt.subplots(figsize=(3.8, 3.15))
        figure.subplots_adjust(top=0.76, bottom=0.19, left=0.22, right=0.97)
        handles = renderer(axis, records, sizes, colors)
        _panel_label(axis, label)
        _legend(figure, handles)
        outputs.extend(_save_figure(figure, visualization, stem))
        plt.close(figure)
    return outputs


def _write_csv(path: Path, records: list[dict[str, object]]) -> None:
    if not records:
        raise ValueError("cannot write an empty benchmark summary")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(
    run_root: Path,
    output: Path,
    palette: Path,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
) -> Path:
    """Create an immutable accuracy/resource evidence bundle from 16 completed runs."""
    records, input_hashes = collect_completed_runs(run_root, sizes)
    colors, palette_version = _load_palette(palette.resolve(strict=True))
    output = require_new_directory(output)
    visualization = output / "visualization"
    visualization.mkdir()
    source_data = visualization / "source_data.csv"
    _write_csv(source_data, records)
    summary_csv = output / "input_size_summary.csv"
    _write_csv(summary_csv, records)
    figure_names = _render_figures(records, visualization, sizes, colors)

    manifest = {
        "technical_status": "PASS",
        "scientific_status": "PROVISIONAL",
        "claim": "The bundle compares phase-recovery accuracy and measured computational resources across four prespecified input sizes.",
        "decision": "No independent-generalization or algorithm-selection claim is authorized; this is a single deterministic development-cohort input-scale benchmark.",
        "scope": {
            "methods": [display_name for _, display_name, _ in DISPLAY_METHODS],
            "sizes": list(sizes),
            "subsets": "one deterministic nested CT-by-ZT-stratified family; no repeated experiment seeds",
            "resource_labels": {
                "ClockVAE": "frozen-checkpoint inference",
                "Tempo": "fit plus inference",
                "Cyclum": "fit plus inference",
                "CYCLOPS": "fit plus inference",
            },
        },
        "plotting_code": str(Path(__file__).resolve()),
        "plotting_code_sha256": sha256_file(Path(__file__).resolve()),
        "palette": {
            "path": str(palette.resolve(strict=True)),
            "sha256": sha256_file(palette.resolve(strict=True)),
            "version": palette_version,
            "method_colors": {method: colors[key] for method, key in METHOD_COLORS.items()},
        },
        "inputs": input_hashes,
        "outputs": {
            name: sha256_file(visualization / name)
            for name in [*figure_names, "source_data.csv"]
        },
        "summary_csv_sha256": sha256_file(summary_csv),
        "parameters": {
            "dpi": 300,
            "accuracy_interval": "95% CT-by-ZT stratified percentile bootstrap CI",
            "gpu_memory": "peak process-tree attributable GPU memory, MiB",
            "gpu_utilization": "not plotted; device-wide utilization is retained in source_data.csv",
            "legacy_resources": "CPU and GPU-memory panels are omitted by author request; unverified measurements remain missing and original values and source hashes are retained for audit, not comparison.",
        },
    }
    write_json(visualization / "figure_manifest.json", manifest)
    write_json(
        visualization / "visual_qa_report.json",
        {
            "technical_status": "PASS",
            "manual_review_status": "PENDING",
            "exports": {name: (visualization / name).stat().st_size for name in figure_names},
            "language": "English",
            "style": "Arial, white background, 300 dpi PNG, editable SVG/PDF, shared top frameless legends, color-plus-marker method encoding, no in-panel legends or footer annotations",
            "layout": "one four-panel double-column composite plus four single-panel exports",
            "data_integrity": "All 16 completed method/evaluation/resource records were required before rendering.",
        },
    )
    (visualization / "decision.md").write_text(
        "# Stage1 v31 input-scale benchmark\n\n"
        "Technical status: PASS. Scientific status: PROVISIONAL. This deterministic development-cohort comparison "
        "reports phase recovery and operational resources, not independent external generalization or ClockVAE training sample efficiency.\n",
        encoding="utf-8",
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--palette", required=True, type=Path)
    parser.add_argument("--sizes", default=",".join(str(size) for size in DEFAULT_SIZES))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = summarize(args.run_root, args.output, args.palette, parse_sizes(args.sizes))
    print(f"Stage1 v31 input-scale summary: PASS -> {output}")


if __name__ == "__main__":
    main()
