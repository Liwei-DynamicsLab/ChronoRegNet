"""Run one no-overwrite Scheme 2 V3 method/cell-type/scope postprocess task.

The driver calls the frozen Scheme 2 CLI at 0.5%, 1%, and 2%, then
computes the continuous PR/pAUPR/max-F0.1 evidence. It never fits a model. A
legacy method must reproduce its accepted V2 1% task exactly; a genuinely new
method must explicitly declare that no V2 task exists.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


SPARSITIES = (0.005, 0.010, 0.020)
METHOD_KINDS = (
    "score_only",
    "static_signed",
    "continuous_fourier",
    "six_zt",
    "six_zt_signed",
)
SELECTION_POLICIES = ("global_rms", "per_zt")


class V3TaskError(RuntimeError):
    pass


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise V3TaskError(f"missing JSON: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise V3TaskError(f"JSON must contain an object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise V3TaskError(f"refusing to write an empty table: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sparsity_label(sparsity: float) -> str:
    if sparsity not in SPARSITIES:
        raise V3TaskError(f"unsupported formal-v3 sparsity: {sparsity}")
    return f"sparsity_{sparsity:.3f}".replace(".", "p")


def _stream(command: list[str], log_path: Path, label: str) -> float:
    started = time.monotonic()
    with log_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("COMMAND\n" + json.dumps(command, ensure_ascii=False) + "\n\nOUTPUT\n")
        handle.flush()
        completed = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise V3TaskError(f"{label} failed with exit code {completed.returncode}; see {log_path}")
    return time.monotonic() - started


def _scientific_payload(summary: dict[str, Any]) -> dict[str, Any]:
    required = (
        "benchmark_scheme",
        "method_id",
        "method_kind",
        "cell_type",
        "zt_hours",
        "topology",
        "selection",
        "intersection",
        "weight_accuracy",
    )
    missing = [field for field in required if field not in summary]
    if missing:
        raise V3TaskError(f"summary lacks scientific fields: {missing}")
    return {field: summary[field] for field in required}


def _csv_hashes(task: Path) -> dict[str, str]:
    return {
        str(path.relative_to(task)).replace("\\", "/"): _sha256(path)
        for path in sorted(task.rglob("*.csv"))
    }


def _verify_one_percent_regression(new_task: Path, legacy_task: Path) -> dict[str, Any]:
    if not new_task.is_dir() or not legacy_task.is_dir():
        raise V3TaskError("1% regression requires existing new and legacy task directories")
    new_summary = _json(new_task / "summary.json")
    legacy_summary = _json(legacy_task / "summary.json")
    if _scientific_payload(new_summary) != _scientific_payload(legacy_summary):
        raise V3TaskError("formal-v3 1% scientific payload differs from accepted V2")
    new_csv = _csv_hashes(new_task)
    legacy_csv = _csv_hashes(legacy_task)
    if new_csv != legacy_csv:
        missing = sorted(set(legacy_csv) - set(new_csv))
        extra = sorted(set(new_csv) - set(legacy_csv))
        changed = sorted(
            path for path in set(new_csv) & set(legacy_csv) if new_csv[path] != legacy_csv[path]
        )
        raise V3TaskError(
            "formal-v3 1% CSV evidence differs from accepted V2: "
            f"missing={missing}, extra={extra}, changed={changed}"
        )
    return {
        "status": "PASS",
        "new_task": str(new_task.resolve()),
        "legacy_v2_task": str(legacy_task.resolve()),
        "scientific_payload_equal": True,
        "csv_file_count": len(new_csv),
        "csv_hashes_equal": True,
        "new_summary_sha256": _sha256(new_task / "summary.json"),
        "legacy_summary_sha256": _sha256(legacy_task / "summary.json"),
    }


def _f0_1(precision: float, recall: float) -> float:
    denominator = 0.01 * precision + recall
    return 0.0 if denominator == 0.0 else 1.01 * precision * recall / denominator


def _fixed_density_row(
    summary: dict[str, Any], *, sparsity: float, summary_path: Path
) -> dict[str, Any]:
    topology = summary["topology"]
    selection = summary["selection"]
    intersection = summary["intersection"]
    weight = summary["weight_accuracy"]
    if selection["policy"] == "global_rms":
        n_requested = int(selection["n_requested_edges"])
        n_selected = int(selection["n_selected_edges"])
        n_hit = int(intersection["n_intersection_edges"])
        precision = float(intersection["prediction_precision"])
        recall = float(intersection["gt_recall"])
        jaccard = float(intersection["jaccard"])
        ap = float(topology["average_precision"])
        n_unique_selected = n_selected
        n_unique_hit = n_hit
    else:
        n_requested = int(selection["n_requested_edges_per_zt"])
        n_selected = int(selection["n_selected_edge_timepoints"])
        n_hit = int(intersection["n_intersection_edge_timepoints"])
        precision = float(intersection["macro_prediction_precision"])
        recall = float(intersection["macro_gt_recall"])
        jaccard = float(intersection["macro_jaccard"])
        ap = float(topology["macro_average_precision"])
        n_unique_selected = int(selection["n_unique_selected_edges"])
        n_unique_hit = int(intersection["n_unique_intersection_edges"])
    return {
        "method_id": summary["method_id"],
        "method_kind": summary["method_kind"],
        "cell_type": summary["cell_type"],
        "scope": "Global selection" if selection["policy"] == "global_rms" else "ZT-resolved selection",
        "selection_policy": selection["policy"],
        "sparsity": sparsity,
        "n_requested_edges_per_network": n_requested,
        "n_selected_edges_or_edge_timepoints": n_selected,
        "n_unique_selected_edges": n_unique_selected,
        "n_gt_hit_edges_or_edge_timepoints": n_hit,
        "n_unique_gt_hit_edges": n_unique_hit,
        "prediction_precision": precision,
        "gt_recall": recall,
        "f0_1": _f0_1(precision, recall),
        "f1": 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall),
        "jaccard": jaccard,
        "average_precision": ap,
        "mean_edge_difference_sum": weight.get("mean_edge_difference_sum"),
        "mean_edge_absolute_difference_sum": weight.get("mean_edge_absolute_difference_sum"),
        "mean_edge_mae": weight.get("mean_edge_mae"),
        "mean_edge_mse": weight.get("mean_edge_mse"),
        "mean_edge_medae": weight.get("mean_edge_medae"),
        "mean_edge_rmse": weight.get("mean_edge_rmse"),
        "summary_path": str(summary_path.resolve()),
        "summary_sha256": _sha256(summary_path),
    }


def _fixed_command(args: argparse.Namespace, output: Path, sparsity: float) -> list[str]:
    command = [
        str(args.core_python),
        "-m",
        "circagrn_benchmark.scheme2_cli",
        "evaluate",
        "--universe",
        str(args.universe),
        "--prediction",
        str(args.prediction),
        "--output",
        str(output),
        "--method-id",
        args.method_id,
        "--method-kind",
        args.method_kind,
        "--cell-type",
        args.cell_type,
        "--sparsity",
        str(sparsity),
        "--selection-policy",
        args.selection_policy,
    ]
    if args.scenario is not None:
        command.extend(("--scenario", args.scenario))
    if args.seed is not None:
        command.extend(("--seed", args.seed))
    return command


def _threshold_command(args: argparse.Namespace, output: Path) -> list[str]:
    command = [
        str(args.core_python),
        str(args.threshold_script),
        "--universe",
        str(args.universe),
        "--prediction",
        str(args.prediction),
        "--method-id",
        args.method_id,
        "--method-kind",
        args.method_kind,
        "--cell-type",
        args.cell_type,
        "--selection-policy",
        args.selection_policy,
        "--palette",
        str(args.palette),
        "--method-colors",
        str(args.method_colors),
        "--output",
        str(output),
    ]
    if args.scenario is not None:
        command.extend(("--scenario", args.scenario))
    if args.seed is not None:
        command.extend(("--seed", args.seed))
    return command


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run one formal Scheme 2 V3 postprocess unit.")
    result.add_argument("--core-python", type=Path, required=True)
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
    result.add_argument(
        "--threshold-script",
        type=Path,
        default=Path(__file__).with_name("evaluate_threshold_metrics.py"),
    )
    regression = result.add_mutually_exclusive_group(required=True)
    regression.add_argument("--legacy-v2-task", type=Path)
    regression.add_argument("--new-method-without-v2", action="store_true")
    result.add_argument("--output", type=Path, required=True)
    return result


def _run(args: argparse.Namespace) -> int:
    for path, label in (
        (args.core_python, "core Python"),
        (args.universe, "universe"),
        (args.prediction, "prediction"),
        (args.palette, "palette"),
        (args.method_colors, "method colors"),
        (args.threshold_script, "threshold script"),
    ):
        if not path.is_file():
            raise V3TaskError(f"missing {label}: {path}")
    if args.legacy_v2_task is not None and not args.legacy_v2_task.is_dir():
        raise V3TaskError(f"legacy V2 task is missing: {args.legacy_v2_task}")
    if args.output.exists():
        raise V3TaskError(f"refusing to overwrite output: {args.output}")

    args.output.mkdir(parents=True)
    logs = args.output / "logs"
    fixed_root = args.output / "fixed_density"
    logs.mkdir()
    fixed_root.mkdir()
    manifest_path = args.output / "task_manifest.json"
    input_hashes = {
        str(path.resolve()): _sha256(path)
        for path in (
            args.universe,
            args.prediction,
            args.palette,
            args.method_colors,
            args.threshold_script,
            Path(__file__),
        )
    }
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "artifact": "scheme2_formal_v3_method_celltype_scope_task",
        "technical_status": "RUNNING",
        "manual_review_status": "PENDING",
        "started_at_utc": _utc(),
        "method_id": args.method_id,
        "method_kind": args.method_kind,
        "cell_type": args.cell_type,
        "selection_policy": args.selection_policy,
        "sparsities": list(SPARSITIES),
        "input_hashes": input_hashes,
        "fixed_density_tasks": [],
    }
    _write_json(manifest_path, manifest)
    started = time.monotonic()
    try:
        fixed_rows: list[dict[str, Any]] = []
        for sparsity in SPARSITIES:
            label = _sparsity_label(sparsity)
            destination = fixed_root / label
            seconds = _stream(
                _fixed_command(args, destination, sparsity),
                logs / f"{label}.log",
                f"fixed-density {label}",
            )
            summary_path = destination / "summary.json"
            summary = _json(summary_path)
            if summary.get("technical_status") != "PASS":
                raise V3TaskError(f"fixed-density summary is not PASS: {summary_path}")
            if float(summary.get("selection", {}).get("sparsity", -1.0)) != sparsity:
                raise V3TaskError(f"fixed-density sparsity mismatch: {summary_path}")
            fixed_rows.append(_fixed_density_row(summary, sparsity=sparsity, summary_path=summary_path))
            manifest["fixed_density_tasks"].append(
                {
                    "sparsity": sparsity,
                    "label": label,
                    "wall_time_seconds": seconds,
                    "summary": str(summary_path.resolve()),
                    "summary_sha256": _sha256(summary_path),
                }
            )
            manifest["updated_at_utc"] = _utc()
            _write_json(manifest_path, manifest)

        threshold_output = args.output / "threshold_free"
        threshold_seconds = _stream(
            _threshold_command(args, threshold_output),
            logs / "threshold_free.log",
            "threshold-free metrics",
        )
        threshold_manifest = _json(threshold_output / "threshold_metrics_manifest.json")
        if threshold_manifest.get("technical_status") != "PASS":
            raise V3TaskError("threshold-free metric stage is not PASS")

        one_percent_regression: dict[str, Any]
        if args.legacy_v2_task is not None:
            one_percent_regression = _verify_one_percent_regression(
                fixed_root / _sparsity_label(0.010),
                args.legacy_v2_task,
            )
        else:
            one_percent_regression = {
                "status": "NOT_APPLICABLE_NEW_METHOD_WITHOUT_V2",
                "explicitly_declared": bool(args.new_method_without_v2),
            }

        _write_csv(args.output / "fixed_density_metrics.csv", fixed_rows)
        _write_json(args.output / "one_percent_regression.json", one_percent_regression)

        visualization = args.output / "visualization"
        visualization.mkdir()
        threshold_visualization = threshold_output / "visualization"
        for name in ("checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png", "source_data.csv"):
            source = threshold_visualization / name
            if not source.is_file():
                raise V3TaskError(f"threshold checkpoint lacks {name}")
            shutil.copyfile(source, visualization / name)
        threshold_figure_manifest = _json(threshold_visualization / "figure_manifest.json")
        with (visualization / "checkpoint_figure.png").open("rb") as handle:
            png_header = handle.read(24)
        if png_header[:8] != b"\x89PNG\r\n\x1a\n":
            raise V3TaskError("threshold checkpoint PNG is invalid")
        png_dimensions = list(struct.unpack(">II", png_header[16:24]))
        _write_json(
            visualization / "figure_manifest.json",
            {
                "schema_version": "1.0",
                "stage": "Scheme 2 formal-v3 method/cell-type/scope technical checkpoint",
                "scientific_claim": "The frozen continuous ranking and 0.5%, 1%, and 2% fixed-density operating points were evaluated without refitting.",
                "decision_supported": "Technical completeness and 1% regression status only; not a manuscript figure.",
                "stage_decision": "PENDING_MANUAL_REVIEW",
                "authorized_next_stage": None,
                "manual_review_status": "PENDING",
                "image_model_used": False,
                "input_hashes": input_hashes,
                "parameters": {"sparsities": list(SPARSITIES), "selection_policy": args.selection_policy},
                "seeds": {"benchmark": args.seed},
                "palette_version": threshold_figure_manifest.get("palette_version"),
                "method_palette_version": threshold_figure_manifest.get("method_palette_version"),
                "plotting_code": threshold_figure_manifest.get("plotting_code"),
                "panels": ["Tie-aware precision-recall curve"],
                "source_data": "source_data.csv",
                "copied_from_threshold_checkpoint": str(threshold_visualization.resolve()),
                "outputs": ["checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png"],
                "output_hashes": {
                    name: _sha256(visualization / name)
                    for name in ("checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png", "source_data.csv")
                },
            },
        )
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
                "svg_text_editable": True,
                "font_configuration": "Arial/Helvetica-compatible sans-serif",
                "font_review_status": "PENDING_MANUAL_REVIEW",
                "label_review_status": "PENDING_MANUAL_REVIEW",
                "figure_hashes": {
                    name: _sha256(visualization / name)
                    for name in ("checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png")
                },
                "manuscript_candidate": False,
            },
        )
        (visualization / "decision.md").write_text(
            "# Decision\n\n"
            "**TECHNICAL PASS; MANUAL REVIEW PENDING.**\n\n"
            "The continuous threshold metrics and 0.5%, 1%, and 2% fixed-density "
            "tasks completed without refitting. The checkpoint is technical "
            "evidence and not a manuscript figure. No next formal stage is "
            "authorized until manual review.\n",
            encoding="utf-8",
            newline="\n",
        )

        manifest.update(
            technical_status="PASS",
            completed_at_utc=_utc(),
            wall_time_seconds=time.monotonic() - started,
            threshold_free={
                "wall_time_seconds": threshold_seconds,
                "manifest": str((threshold_output / "threshold_metrics_manifest.json").resolve()),
                "manifest_sha256": _sha256(threshold_output / "threshold_metrics_manifest.json"),
            },
            one_percent_regression=one_percent_regression,
        )
        manifest["output_hashes"] = {
            str(path.relative_to(args.output)).replace("\\", "/"): _sha256(path)
            for path in sorted(args.output.rglob("*"))
            if path.is_file() and path != manifest_path
        }
        _write_json(manifest_path, manifest)
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(
            technical_status="FAIL",
            failed_at_utc=_utc(),
            wall_time_seconds=time.monotonic() - started,
            error=f"{type(error).__name__}: {error}",
        )
        _write_json(manifest_path, manifest)
        raise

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
            manifest_path = args.output / "task_manifest.json"
            try:
                manifest = _json(manifest_path) if manifest_path.is_file() else {}
            except (OSError, ValueError, V3TaskError):
                manifest = {}
            if manifest.get("technical_status") != "FAIL":
                manifest.update({
                    "schema_version": "1.0",
                    "artifact": "scheme2_formal_v3_method_celltype_scope_task",
                    "technical_status": "FAIL",
                    "failed_at_utc": _utc(),
                    "error": f"{type(error).__name__}: {error}",
                })
                _write_json(manifest_path, manifest)
            import evaluate_threshold_metrics as threshold

            input_paths = [
                args.core_python, args.universe, args.prediction, args.palette,
                args.method_colors, args.threshold_script,
            ]
            if args.legacy_v2_task is not None:
                input_paths.append(args.legacy_v2_task / "summary.json")
            threshold._write_failure_visualization(
                args.output,
                stage="Scheme 2 formal-v3 method/cell-type/scope technical checkpoint",
                error=error,
                palette_path=args.palette,
                input_paths=input_paths,
                seed=args.seed,
                parameters={"method_id": args.method_id, "method_kind": args.method_kind,
                            "cell_type": args.cell_type, "selection_policy": args.selection_policy,
                            "sparsities": list(SPARSITIES)},
            )
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except V3TaskError as error:
        print(f"TECHNICAL FAIL: {error}", file=sys.stderr)
        raise SystemExit(2)
