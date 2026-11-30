"""Compute Scheme 2 V3 threshold-free metrics from frozen continuous scores.

Run this script with the registered benchmark core Python environment. It imports the
frozen Scheme 2 readers so prediction parsing and score construction remain
identical to the accepted evaluator. It never selects a fixed-density support,
fits a model, or overwrites an output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


RECALL_CAP = 0.3
F_BETA = 0.1
SELECTION_POLICIES = ("global_rms", "per_zt")
METHOD_KINDS = (
    "score_only",
    "static_signed",
    "continuous_fourier",
    "six_zt",
    "six_zt_signed",
)


class ThresholdMetricError(RuntimeError):
    pass


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ThresholdMetricError(f"refusing to write an empty table: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _f_beta(precision: float, recall: float, beta: float = F_BETA) -> float:
    beta2 = beta * beta
    denominator = beta2 * precision + recall
    if denominator == 0.0:
        return 0.0
    return (1.0 + beta2) * precision * recall / denominator


def _score_groups(
    labels: Sequence[bool | int], scores: Sequence[float]
) -> list[tuple[float, int, int]]:
    if len(labels) != len(scores) or not labels:
        raise ThresholdMetricError("labels and scores must have the same non-zero length")
    pairs: list[tuple[float, int]] = []
    for label, score in zip(labels, scores):
        if label not in (0, 1):
            raise ThresholdMetricError("labels must be binary")
        binary = int(label)
        numeric = float(score)
        if not math.isfinite(numeric):
            raise ThresholdMetricError("scores must be finite")
        pairs.append((numeric, binary))
    pairs.sort(key=lambda item: item[0], reverse=True)
    groups: list[tuple[float, int, int]] = []
    for score, label in pairs:
        if groups and score == groups[-1][0]:
            old_score, positives, total = groups[-1]
            groups[-1] = (old_score, positives + label, total + 1)
        else:
            groups.append((score, label, 1))
    return groups


def _curve_and_summary(
    labels: Sequence[bool | int], scores: Sequence[float]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups = _score_groups(labels, scores)
    positives = sum(group[1] for group in groups)
    total = sum(group[2] for group in groups)
    if positives == 0:
        raise ThresholdMetricError("the evaluation universe contains no positive edge")

    curve: list[dict[str, Any]] = []
    true_positive = 0
    retrieved = 0
    average_precision = 0.0
    partial_aupr = 0.0
    previous_recall = 0.0
    partial_previous_recall = 0.0

    for index, (threshold, group_positive, group_total) in enumerate(groups, start=1):
        true_positive += group_positive
        retrieved += group_total
        false_positive = retrieved - true_positive
        recall = true_positive / positives
        precision = true_positive / retrieved
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall

        partial_end = min(recall, RECALL_CAP)
        if partial_end > partial_previous_recall:
            partial_aupr += (partial_end - partial_previous_recall) * precision
            partial_previous_recall = partial_end

        curve.append(
            {
                "cutoff_index": index,
                "threshold": threshold,
                "n_selected_with_ties": retrieved,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "precision": precision,
                "recall": recall,
                "f0_1": _f_beta(precision, recall),
            }
        )

    maximum = max(curve, key=lambda row: float(row["f0_1"]))
    summary = {
        "n_universe_edges": total,
        "n_gt_edges": positives,
        "prevalence": positives / total,
        "n_distinct_score_cutoffs": len(groups),
        "n_nonzero_scored_edges": sum(total_in_group for score, _, total_in_group in groups if score > 0.0),
        "average_precision_selection_score": average_precision,
        "partial_aupr_recall_0_0p3": partial_aupr,
        "partial_aupr_recall_0_0p3_normalized": partial_aupr / RECALL_CAP,
        "max_f0_1": maximum["f0_1"],
        "max_f0_1_threshold": maximum["threshold"],
        "max_f0_1_n_selected_with_ties": maximum["n_selected_with_ties"],
        "max_f0_1_true_positive": maximum["true_positive"],
        "max_f0_1_false_positive": maximum["false_positive"],
        "max_f0_1_precision": maximum["precision"],
        "max_f0_1_recall": maximum["recall"],
    }
    return curve, summary


def _read_palette(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not {"palette_version", "zeitgeber_time"}.issubset(value):
        raise ThresholdMetricError(f"invalid project palette: {path}")
    return value


def _read_method_colors(path: Path, method_id: str) -> tuple[dict[str, Any], str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    methods = value.get("methods") if isinstance(value, dict) else None
    if not isinstance(methods, dict) or method_id not in methods:
        raise ThresholdMetricError(f"method color is not registered for {method_id}: {path}")
    return value, str(methods[method_id])


def _plot_checkpoint(
    rows: Sequence[dict[str, Any]],
    *,
    method_id: str,
    cell_type: str,
    selection_policy: str,
    palette: dict[str, Any],
    method_color: str,
    output: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ThresholdMetricError("matplotlib is required for the stage checkpoint") from error

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
        }
    )
    figure, axis = plt.subplots(figsize=(5.2, 3.9), facecolor="white")
    axis.set_facecolor("white")
    if selection_policy == "global_rms":
        axis.plot(
            [float(row["recall"]) for row in rows],
            [float(row["precision"]) for row in rows],
            color=method_color,
            linewidth=1.5,
            label="Global",
        )
    else:
        zt_colors = palette["zeitgeber_time"]
        for hour in (0, 4, 8, 12, 16, 20):
            subset = [row for row in rows if int(row["ZT"]) == hour]
            axis.plot(
                [float(row["recall"]) for row in subset],
                [float(row["precision"]) for row in subset],
                color=str(zt_colors[f"ZT{hour}"]),
                linewidth=1.2,
                label=f"ZT{hour}",
            )
    prevalence = float(rows[0]["prevalence"])
    axis.axhline(prevalence, color="#9A9A9A", linewidth=0.7, linestyle="--")
    axis.set_xlim(0.0, RECALL_CAP)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(f"{method_id} · {cell_type}")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, fontsize=7, ncol=3 if selection_policy == "per_zt" else 1)
    figure.tight_layout()
    figure.savefig(output / "checkpoint_figure.svg", bbox_inches="tight", facecolor="white")
    figure.savefig(output / "checkpoint_figure.pdf", bbox_inches="tight", facecolor="white")
    figure.savefig(output / "checkpoint_figure.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _write_failure_visualization(
    output: Path,
    *,
    stage: str,
    error: BaseException,
    palette_path: Path,
    input_paths: Sequence[Path],
    seed: str | None,
    parameters: dict[str, Any],
) -> None:
    visualization = output / "visualization"
    archived: Path | None = None
    if visualization.exists():
        diagnostics = output / "diagnostics"
        diagnostics.mkdir(exist_ok=True)
        archived = diagnostics / "visualization_before_failure"
        if archived.exists():
            raise ThresholdMetricError(f"refusing to overwrite prior visualization: {archived}")
        visualization.rename(archived)
    visualization.mkdir()

    reason = f"{type(error).__name__}: {error}"
    existing_files = sorted(
        str(path.relative_to(output)).replace("\\", "/")
        for path in output.rglob("*")
        if path.is_file() and visualization not in path.parents
    )
    _write_csv(
        visualization / "source_data.csv",
        [{"stage": stage, "status": "FAIL", "reason": reason,
          "existing_files": ";".join(existing_files)}],
    )
    palette_version = None
    fail_color = "#B22222"
    if palette_path.is_file():
        try:
            palette = json.loads(palette_path.read_text(encoding="utf-8"))
            palette_version = palette.get("palette_version")
            fail_color = palette.get("semantic", {}).get("fail", fail_color)
        except (OSError, ValueError, AttributeError):
            pass

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    figure, axis = plt.subplots(figsize=(7.2, 2.4), facecolor="white")
    axis.set_facecolor("white")
    axis.axis("off")
    axis.text(0.04, 0.72, "Technical checkpoint: FAIL", color=fail_color,
              fontsize=12, ha="left", va="center", transform=axis.transAxes)
    axis.text(0.04, 0.42, reason[:240], fontsize=8, ha="left", va="center",
              transform=axis.transAxes, wrap=True)
    axis.text(0.04, 0.16, "No next formal stage is authorized.", fontsize=8,
              ha="left", va="center", transform=axis.transAxes)
    figure.savefig(visualization / "checkpoint_figure.svg", facecolor="white")
    figure.savefig(visualization / "checkpoint_figure.pdf", facecolor="white")
    figure.savefig(visualization / "checkpoint_figure.png", dpi=300, facecolor="white")
    plt.close(figure)

    figures = ("checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png")
    with (visualization / "checkpoint_figure.png").open("rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ThresholdMetricError("failure checkpoint PNG is invalid")
    dimensions = list(struct.unpack(">II", header[16:24]))
    hashes = {name: _sha256(visualization / name) for name in figures}
    hashes["source_data.csv"] = _sha256(visualization / "source_data.csv")
    _write_json(visualization / "figure_manifest.json", {
        "schema_version": "1.0",
        "stage": stage,
        "scientific_claim": "The technical checkpoint did not complete successfully.",
        "decision_supported": reason,
        "stage_decision": "FAIL",
        "authorized_next_stage": None,
        "input_hashes": {str(path.resolve()): _sha256(path) for path in input_paths if path.is_file()},
        "missing_inputs": [str(path.resolve()) for path in input_paths if not path.is_file()],
        "parameters": parameters,
        "seeds": {"benchmark": seed},
        "palette_version": palette_version,
        "plotting_code": {"path": str(Path(__file__).resolve()), "sha256": _sha256(Path(__file__))},
        "panels": ["technical failure reason"],
        "source_data": "source_data.csv",
        "outputs": list(figures),
        "output_hashes": hashes,
        "archived_visualization": (
            str(archived.relative_to(output)).replace("\\", "/") if archived else None
        ),
        "manual_review_status": "PENDING",
        "image_model_used": False,
    })
    _write_json(visualization / "visual_qa_report.json", {
        "technical_status": "FAIL",
        "manual_review_status": "PENDING",
        "checked_at_utc": _utc(),
        "white_background": True,
        "png_dpi": 300,
        "png_dimensions": dimensions,
        "svg_text_editable": True,
        "font_configuration": "Arial/Helvetica-compatible sans-serif",
        "font_review_status": "PENDING_MANUAL_REVIEW",
        "label_check": "FAILURE_REASON_PRESENT",
        "output_hashes": hashes,
        "critical_issues": [reason],
    })
    (visualization / "decision.md").write_text(
        f"# Decision\n\n**FAIL.** {reason}\n\n"
        "No next formal stage is authorized. Existing numeric files are retained "
        "for diagnosis and regeneration.\n",
        encoding="utf-8", newline="\n",
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Compute formal-v3 tie-aware PR, pAUPR, and max-F0.1.")
    result.add_argument("--universe", type=Path, required=True)
    result.add_argument("--prediction", type=Path, required=True)
    result.add_argument("--method-id", required=True)
    result.add_argument("--method-kind", choices=METHOD_KINDS, required=True)
    result.add_argument("--cell-type", required=True)
    result.add_argument("--scenario")
    result.add_argument("--seed")
    result.add_argument("--selection-policy", choices=SELECTION_POLICIES, required=True)
    result.add_argument("--palette", type=Path, required=True)
    result.add_argument("--method-colors", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    return result


def _run(args: argparse.Namespace) -> int:
    for path, label in (
        (args.universe, "universe"),
        (args.prediction, "prediction"),
        (args.palette, "palette"),
        (args.method_colors, "method colors"),
    ):
        if not path.is_file():
            raise ThresholdMetricError(f"missing {label}: {path}")
    if args.output.exists():
        raise ThresholdMetricError(f"refusing to overwrite output: {args.output}")

    try:
        from circagrn_benchmark.scheme2 import (
            ZT_HOURS,
            _read_predictions,
            _read_universe,
        )
    except ImportError as error:
        raise ThresholdMetricError(
            "run with the registered chronoreg-bm-core Python environment"
        ) from error

    universe, _, _ = _read_universe(
        args.universe,
        cell_type=args.cell_type,
        scenario=args.scenario,
        seed=args.seed,
        target_filter=None,
    )
    raw_predictions = _read_predictions(
        args.prediction,
        method_kind=args.method_kind,
        source_column=None,
        target_column=None,
        score_column=None,
        weight_column=None,
    )
    predictions = {key: prediction for key, prediction in raw_predictions.items() if key in universe}
    labels = [edge.is_true for edge in universe.values()]

    summary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    networks: list[tuple[str, int | str, list[float]]] = []
    if args.selection_policy == "global_rms":
        networks.append(
            (
                "Global selection",
                "",
                [
                    0.0 if key not in predictions else predictions[key].selection_magnitude()
                    for key in universe
                ],
            )
        )
    else:
        for hour in ZT_HOURS:
            networks.append(
                (
                    "ZT-resolved selection",
                    hour,
                    [
                        0.0 if key not in predictions else abs(predictions[key].weight(hour))
                        for key in universe
                    ],
                )
            )

    for scope, hour, scores in networks:
        curve, summary = _curve_and_summary(labels, scores)
        common = {
            "method_id": args.method_id,
            "method_kind": args.method_kind,
            "cell_type": args.cell_type,
            "scope": scope,
            "selection_policy": args.selection_policy,
            "ZT": hour,
        }
        summary_rows.append({**common, **summary})
        for row in curve:
            curve_rows.append({**common, "prevalence": summary["prevalence"], **row})

    args.output.mkdir(parents=True)
    visualization = args.output / "visualization"
    visualization.mkdir()
    _write_csv(args.output / "threshold_metrics.csv", summary_rows)
    _write_csv(args.output / "pr_curve.csv", curve_rows)
    _write_csv(visualization / "source_data.csv", curve_rows)

    palette = _read_palette(args.palette)
    method_colors, method_color = _read_method_colors(args.method_colors, args.method_id)
    _plot_checkpoint(
        curve_rows,
        method_id=args.method_id,
        cell_type=args.cell_type,
        selection_policy=args.selection_policy,
        palette=palette,
        method_color=method_color,
        output=visualization,
    )

    scheme2_module_path = Path(inspect.getsourcefile(_read_universe) or "").resolve()
    input_hashes = {
        str(path.resolve()): _sha256(path)
        for path in (args.universe, args.prediction, args.palette, args.method_colors)
    }
    figure_manifest = {
        "schema_version": "1.0",
        "stage": "Scheme 2 formal-v3 threshold-free technical checkpoint",
        "scientific_claim": "Continuous GT-blind edge rankings are evaluated by tie-aware PR, low-recall pAUPR, and max-F0.1.",
        "decision_supported": "Technical completeness only; this checkpoint is not a manuscript figure or manual scientific acceptance.",
        "stage_decision": "PENDING_MANUAL_REVIEW",
        "authorized_next_stage": None,
        "manual_review_status": "PENDING",
        "image_model_used": False,
        "palette_version": palette["palette_version"],
        "method_palette_version": method_colors.get("palette_version"),
        "parameters": {
            "recall_cap": RECALL_CAP,
            "f_beta": F_BETA,
            "tie_policy": "all equal-score edges enter the PR curve together",
            "selection_policy": args.selection_policy,
        },
        "input_hashes": input_hashes,
        "seeds": {"benchmark": args.seed},
        "plotting_code": {"path": str(Path(__file__).resolve()), "sha256": _sha256(Path(__file__))},
        "frozen_core_source": {"path": str(scheme2_module_path), "sha256": _sha256(scheme2_module_path)},
        "source_data": "source_data.csv",
        "panels": ["Tie-aware precision-recall curve"],
        "outputs": ["checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png"],
        "output_hashes": {
            name: _sha256(visualization / name)
            for name in ("checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png", "source_data.csv")
        },
    }
    _write_json(visualization / "figure_manifest.json", figure_manifest)
    with (visualization / "checkpoint_figure.png").open("rb") as handle:
        png_header = handle.read(24)
    if png_header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ThresholdMetricError("checkpoint PNG is invalid")
    png_dimensions = list(struct.unpack(">II", png_header[16:24]))
    _write_json(
        visualization / "visual_qa_report.json",
        {
            "technical_status": "PASS",
            "manual_review_status": "PENDING",
            "checked_at_utc": _utc(),
            "quantitative_plot": True,
            "image_model_used": False,
            "white_background": True,
            "png_dpi": 300,
            "png_dimensions": png_dimensions,
            "font_configuration": "Arial/Helvetica-compatible sans-serif",
            "font_review_status": "PENDING_MANUAL_REVIEW",
            "label_review_status": "PENDING_MANUAL_REVIEW",
            "figure_hashes": {
                name: _sha256(visualization / name)
                for name in ("checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png")
            },
            "x_axis_starts_at_zero": True,
            "y_axis_starts_at_zero": True,
            "recall_cap_shown": RECALL_CAP,
        },
    )
    (visualization / "decision.md").write_text(
        "# Decision\n\n"
        "**TECHNICAL PASS; MANUAL REVIEW PENDING.**\n\n"
        "Tie-aware PR, low-recall pAUPR, and max-F0.1 were calculated from the "
        "frozen continuous ranking. The checkpoint is technical evidence only "
        "and is not a manuscript figure. No next formal stage is authorized "
        "until manual review.\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": "1.0",
        "artifact": "scheme2_formal_v3_threshold_metrics",
        "technical_status": "PASS",
        "manual_review_status": "PENDING",
        "completed_at_utc": _utc(),
        "method_id": args.method_id,
        "method_kind": args.method_kind,
        "cell_type": args.cell_type,
        "selection_policy": args.selection_policy,
        "input_hashes": input_hashes,
        "n_threshold_summary_rows": len(summary_rows),
        "n_pr_curve_rows": len(curve_rows),
        "output_hashes": {
            str(path.relative_to(args.output)).replace("\\", "/"): _sha256(path)
            for path in sorted(args.output.rglob("*"))
            if path.is_file()
        },
    }
    _write_json(args.output / "threshold_metrics_manifest.json", manifest)
    print(json.dumps({"technical_status": "PASS", "output": str(args.output)}, ensure_ascii=False))
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    output_existed = args.output.exists()
    try:
        return _run(args)
    except (Exception, KeyboardInterrupt) as error:
        if not output_existed:
            args.output.mkdir(parents=True, exist_ok=True)
            input_paths = (args.universe, args.prediction, args.palette, args.method_colors)
            _write_json(args.output / "threshold_metrics_manifest.json", {
                "schema_version": "1.0",
                "artifact": "scheme2_formal_v3_threshold_metrics",
                "technical_status": "FAIL",
                "failed_at_utc": _utc(),
                "error": f"{type(error).__name__}: {error}",
                "input_hashes": {
                    str(path.resolve()): _sha256(path) for path in input_paths if path.is_file()
                },
            })
            _write_failure_visualization(
                args.output,
                stage="Scheme 2 formal-v3 threshold-free technical checkpoint",
                error=error,
                palette_path=args.palette,
                input_paths=input_paths,
                seed=args.seed,
                parameters={"selection_policy": args.selection_policy, "method_kind": args.method_kind,
                            "recall_cap": RECALL_CAP, "f_beta": F_BETA},
            )
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ThresholdMetricError as error:
        print(f"TECHNICAL FAIL: {error}", file=sys.stderr)
        raise SystemExit(2)
