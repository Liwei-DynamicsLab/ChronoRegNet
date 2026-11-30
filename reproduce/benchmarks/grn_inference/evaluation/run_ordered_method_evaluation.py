"""Enforce the V3.2 exact-1% regression gate before downstream endpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import run_method_evaluation as v31
import run_method_evaluation_split_env as v32


RELEASE_ID = "scheme2-formal-v3-contract-20260827-v3"
RESOURCE_FIELDS = (
    "observed_at_utc",
    "elapsed_seconds",
    "phase",
    "process_count",
    "process_tree_cpu_percent",
    "process_tree_rss_bytes",
    "gpu_memory_mib",
    "gpu_status",
)


class OrderedV32TaskError(RuntimeError):
    pass


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise OrderedV32TaskError(f"missing JSON: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise OrderedV32TaskError(f"JSON must contain an object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_resource_header(path: Path) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, fieldnames=RESOURCE_FIELDS, lineterminator="\n").writeheader()


def _append_resource_sample(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESOURCE_FIELDS, lineterminator="\n")
        writer.writerow(row)
        handle.flush()


def _resource_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _split_parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(add_help=False)
    result.add_argument("--plot-python", type=Path, required=True)
    result.add_argument(
        "--threshold-wrapper",
        type=Path,
        default=Path(__file__).with_name("evaluate_threshold_metrics_split_env.py"),
    )
    result.add_argument(
        "--renderer",
        type=Path,
        default=Path(__file__).with_name("render_threshold_checkpoint.py"),
    )
    result.add_argument("--sample-interval-seconds", type=float, default=1.0)
    return result


def _downstream_command(
    args: argparse.Namespace,
    *,
    plot_python: Path,
    threshold_wrapper: Path,
    renderer: Path,
    output: Path,
) -> list[str]:
    command = [
        str(args.core_python),
        str(Path(v32.__file__).resolve()),
        "--core-python",
        str(args.core_python),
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
        "--plot-python",
        str(plot_python),
        "--threshold-wrapper",
        str(threshold_wrapper),
        "--renderer",
        str(renderer),
        "--output",
        str(output),
    ]
    if args.scenario is not None:
        command.extend(("--scenario", args.scenario))
    if args.seed is not None:
        command.extend(("--seed", args.seed))
    if args.legacy_v2_task is not None:
        command.extend(("--legacy-v2-task", str(args.legacy_v2_task)))
    else:
        command.append("--new-method-without-v2")
    return command


def _execute_ordered_phases(
    run_one_percent: Callable[[], None],
    verify_one_percent: Callable[[], dict[str, Any]],
    run_downstream: Callable[[], None],
) -> dict[str, Any]:
    run_one_percent()
    regression = verify_one_percent()
    if regression.get("status") != "PASS":
        raise OrderedV32TaskError(
            f"exact 1% V2 regression did not pass: {regression.get('status')}"
        )
    run_downstream()
    return regression


def _run_with_resources(
    command: Sequence[str],
    *,
    log_path: Path,
    resource_path: Path,
    phase: str,
    campaign_started: float,
    sample_interval_seconds: float,
) -> float:
    try:
        import psutil
    except ImportError as error:
        raise OrderedV32TaskError(
            "ordered controller requires psutil in the registered plotting runtime"
        ) from error

    started = time.monotonic()
    with log_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("COMMAND\n" + json.dumps(list(command), ensure_ascii=False) + "\n\nOUTPUT\n")
        handle.flush()
        process = subprocess.Popen(
            list(command),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        tracked: dict[tuple[int, float], Any] = {}
        while True:
            members: list[Any] = []
            try:
                root = psutil.Process(process.pid)
                members = [root, *root.children(recursive=True)]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            rss = 0
            cpu = 0.0
            live = 0
            cpu_observed = False
            current = {}
            for member in members:
                try:
                    key = (member.pid, member.create_time())
                    probe = tracked.get(key)
                    if probe is None:
                        probe = member
                        probe.cpu_percent(None)
                    else:
                        cpu += float(probe.cpu_percent(None))
                        cpu_observed = True
                    current[key] = probe
                    rss += int(member.memory_info().rss)
                    live += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            tracked = current
            _append_resource_sample(
                resource_path,
                {
                    "observed_at_utc": _utc(),
                    "elapsed_seconds": f"{time.monotonic() - campaign_started:.6f}",
                    "phase": phase,
                    "process_count": live,
                    "process_tree_cpu_percent": f"{cpu:.6f}" if cpu_observed else "",
                    "process_tree_rss_bytes": rss if live else "",
                    "gpu_memory_mib": "",
                    "gpu_status": "not_profiled_cpu_evaluation",
                },
            )
            if process.poll() is not None:
                break
            time.sleep(sample_interval_seconds)
        return_code = process.wait()
    if return_code != 0:
        raise OrderedV32TaskError(
            f"{phase} failed with exit code {return_code}; see {log_path}"
        )
    return time.monotonic() - started


def _resource_summary(path: Path) -> dict[str, Any]:
    rows = _resource_rows(path)
    rss = [int(row["process_tree_rss_bytes"]) for row in rows if row["process_tree_rss_bytes"]]
    cpu = [float(row["process_tree_cpu_percent"]) for row in rows if row["process_tree_cpu_percent"]]
    return {
        "status": "PASS" if rss else "FAIL_NO_VALID_MEMORY_SAMPLES",
        "measurement_scope": "CPU evaluation controller only; not model-training resource performance",
        "wall_time_boundary": "Controller invocation to final sample; includes sampling overhead",
        "valid_rss_samples": len(rss),
        "valid_cpu_samples": len(cpu),
        "sample_count": len(rows),
        "peak_process_tree_rss_bytes": max(rss) if rss else None,
        "peak_process_tree_cpu_percent": max(cpu) if cpu else None,
        "phases": sorted({row["phase"] for row in rows}),
        "gpu_status": "not_profiled_cpu_evaluation",
        "samples_sha256": _sha256(path) if path.is_file() else None,
    }


def _copy_success_visualization(
    *,
    formal_task: Path,
    output: Path,
    resource_path: Path,
    regression: dict[str, Any],
) -> None:
    source = formal_task / "visualization"
    for name in (
        "checkpoint_figure.svg",
        "checkpoint_figure.png",
        "source_data.csv",
        "figure_manifest.json",
        "visual_qa_report.json",
        "decision.md",
    ):
        if not (source / name).is_file():
            raise OrderedV32TaskError(f"downstream visualization lacks {name}")
    destination = output / "visualization"
    shutil.copytree(source, destination)
    shutil.copyfile(resource_path, destination / "source_data_resources.csv")
    figure = _read_json(destination / "figure_manifest.json")
    figure.update(
        source_release_id=RELEASE_ID,
        ordered_regression_gate=regression,
        supplementary_source_data=["source_data_resources.csv"],
        outer_controller={
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__)),
        },
    )
    _write_json(destination / "figure_manifest.json", figure)


def _write_failure_visualization(
    *,
    output: Path,
    resource_path: Path,
    palette_path: Path,
    reason: str,
) -> None:
    visualization = output / "visualization"
    archived_visualization: Path | None = None
    if visualization.exists():
        diagnostics = output / "diagnostics"
        diagnostics.mkdir(exist_ok=True)
        archived_visualization = diagnostics / "visualization_before_failure"
        if archived_visualization.exists():
            raise OrderedV32TaskError(
                f"refusing to overwrite prior visualization: {archived_visualization}"
            )
        visualization.rename(archived_visualization)
    visualization.mkdir()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _resource_rows(resource_path)
    if not rows:
        rows = [
            {
                "observed_at_utc": _utc(),
                "elapsed_seconds": "0",
                "phase": "preflight",
                "process_count": "0",
                "process_tree_cpu_percent": "",
                "process_tree_rss_bytes": "",
                "gpu_memory_mib": "",
                "gpu_status": "not_profiled_cpu_evaluation",
            }
        ]
    with (visualization / "source_data.csv").open(
        "x", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=RESOURCE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    palette = _read_json(palette_path)
    elapsed = [float(row["elapsed_seconds"]) for row in rows]
    rss = [float(row["process_tree_rss_bytes"]) / 2**30 if row["process_tree_rss_bytes"] else math.nan for row in rows]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "svg.fonttype": "none",
        }
    )
    figure, axis = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
    axis.plot(elapsed, rss, color=palette["semantic"]["fail"], marker="o")
    if not any(math.isfinite(value) for value in rss):
        axis.text(0.5, 0.5, "No valid resource samples", transform=axis.transAxes,
                  ha="center", va="center")
    axis.set(
        title="V3.2 ordered gate failure",
        xlabel="Elapsed time (s)",
        ylabel="Process-tree RSS (GiB)",
    )
    axis.set_xlim(left=0.0)
    axis.set_ylim(bottom=0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.savefig(visualization / "checkpoint_figure.svg", facecolor="white")
    figure.savefig(visualization / "checkpoint_figure.png", dpi=300, facecolor="white")
    plt.close(figure)
    _write_json(
        visualization / "figure_manifest.json",
        {
            "schema_version": "1.0",
            "stage": "Scheme 2 formal V3.2 ordered regression gate",
            "scientific_claim": "The ordered evaluation did not pass all required technical checks.",
            "decision_supported": f"FAIL: {reason}",
            "source_release_id": RELEASE_ID,
            "palette_version": palette["palette_version"],
            "source_data": "source_data.csv",
            "plotting_code": {
                "path": str(Path(__file__).resolve()),
                "sha256": _sha256(Path(__file__)),
            },
            "archived_visualization": (
                str(archived_visualization.relative_to(output)).replace("\\", "/")
                if archived_visualization is not None else None
            ),
            "image_model_used": False,
            "outputs": ["checkpoint_figure.svg", "checkpoint_figure.png"],
        },
    )
    _write_json(
        visualization / "visual_qa_report.json",
        {
            "technical_status": "FAIL",
            "manual_review_status": "NOT_REQUIRED_FAILURE",
            "white_background": True,
            "png_dpi": 300,
            "editable_svg": True,
            "critical_issues": [reason],
        },
    )
    (visualization / "decision.md").write_text(
        f"# Decision\n\n**FAIL — {reason}.**\n",
        encoding="utf-8",
        newline="\n",
    )


def main(argv: Iterable[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--threshold-script" in raw:
        raise OrderedV32TaskError(
            "V3.2 forbids --threshold-script overrides; use the frozen threshold wrapper"
        )
    split_args, remaining = _split_parser().parse_known_args(raw)
    args = v31.parser().parse_args(
        [*remaining, "--threshold-script", str(split_args.threshold_wrapper)]
    )
    for path, label in (
        (args.core_python, "core Python"),
        (split_args.plot_python, "plotting Python"),
        (args.universe, "universe"),
        (args.prediction, "prediction"),
        (args.palette, "palette"),
        (args.method_colors, "method colors"),
        (split_args.threshold_wrapper, "threshold wrapper"),
        (split_args.renderer, "renderer"),
        (Path(v32.__file__), "V3.2 downstream runner"),
    ):
        if not path.is_file():
            raise OrderedV32TaskError(f"missing {label}: {path}")
    if args.legacy_v2_task is not None and not args.legacy_v2_task.is_dir():
        raise OrderedV32TaskError(f"legacy V2 task is missing: {args.legacy_v2_task}")
    if not math.isfinite(split_args.sample_interval_seconds) or split_args.sample_interval_seconds <= 0:
        raise OrderedV32TaskError("sample interval must be finite and positive")
    if Path(sys.executable).resolve() != split_args.plot_python.resolve():
        raise OrderedV32TaskError(
            "run the ordered controller with the registered plotting Python"
        )
    if args.output.exists():
        raise OrderedV32TaskError(f"refusing to overwrite output: {args.output}")

    args.output.mkdir(parents=True)
    logs = args.output / "logs"
    logs.mkdir()
    resource_path = args.output / "resource_samples.csv"
    _write_resource_header(resource_path)
    manifest_path = args.output / "ordered_task_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "artifact": "scheme2_formal_v3_2_ordered_method_task",
        "source_release_id": RELEASE_ID,
        "technical_status": "RUNNING",
        "manual_review_status": "PENDING",
        "started_at_utc": _utc(),
        "method_id": args.method_id,
        "method_kind": args.method_kind,
        "cell_type": args.cell_type,
        "selection_policy": args.selection_policy,
        "execution_order": [
            "exact_1pct_generation",
            "exact_1pct_v2_regression",
            "downstream_0p5_1_2pct_threshold_free",
        ],
        "input_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                args.universe,
                args.prediction,
                args.palette,
                args.method_colors,
                split_args.threshold_wrapper,
                split_args.renderer,
                Path(v31.__file__),
                Path(v32.__file__),
                Path(__file__),
            )
        },
    }
    _write_json(manifest_path, manifest)
    campaign_started = time.monotonic()
    formal_task = args.output / "formal_task"
    regression: dict[str, Any] = {
        "status": "NOT_APPLICABLE_NEW_METHOD_WITHOUT_V2",
        "explicitly_declared": bool(args.new_method_without_v2),
    }
    try:
        downstream_command = _downstream_command(
            args,
            plot_python=split_args.plot_python,
            threshold_wrapper=split_args.threshold_wrapper,
            renderer=split_args.renderer,
            output=formal_task,
        )

        def run_downstream() -> None:
            seconds = _run_with_resources(
                downstream_command,
                log_path=logs / "downstream.log",
                resource_path=resource_path,
                phase="downstream",
                campaign_started=campaign_started,
                sample_interval_seconds=split_args.sample_interval_seconds,
            )
            manifest["downstream_wall_time_seconds"] = seconds
            nested = _read_json(formal_task / "task_manifest.json")
            if nested.get("technical_status") != "PASS":
                raise OrderedV32TaskError("downstream V3.2 task is not PASS")

        if args.legacy_v2_task is not None:
            gate_task = args.output / "regression_gate" / "sparsity_0p010"
            gate_task.parent.mkdir()

            def run_one_percent() -> None:
                seconds = _run_with_resources(
                    v31._fixed_command(args, gate_task, 0.010),
                    log_path=logs / "one_percent_gate.log",
                    resource_path=resource_path,
                    phase="one_percent_gate",
                    campaign_started=campaign_started,
                    sample_interval_seconds=split_args.sample_interval_seconds,
                )
                summary = _read_json(gate_task / "summary.json")
                if summary.get("technical_status") != "PASS":
                    raise OrderedV32TaskError("1% gate task is not PASS")
                if float(summary.get("selection", {}).get("sparsity", -1.0)) != 0.010:
                    raise OrderedV32TaskError("1% gate task has the wrong sparsity")
                manifest["one_percent_gate_wall_time_seconds"] = seconds

            def verify_one_percent() -> dict[str, Any]:
                value = v31._verify_one_percent_regression(gate_task, args.legacy_v2_task)
                _write_json(args.output / "regression_gate" / "one_percent_regression.json", value)
                manifest["one_percent_regression"] = value
                manifest["regression_passed_at_utc"] = _utc()
                _write_json(manifest_path, manifest)
                return value

            regression = _execute_ordered_phases(
                run_one_percent,
                verify_one_percent,
                run_downstream,
            )
        else:
            manifest["one_percent_regression"] = regression
            _write_json(manifest_path, manifest)
            run_downstream()

        resources = _resource_summary(resource_path)
        if resources["status"] != "PASS":
            raise OrderedV32TaskError("resource sampling did not produce any record")
        _copy_success_visualization(
            formal_task=formal_task,
            output=args.output,
            resource_path=resource_path,
            regression=regression,
        )
        _write_json(args.output / "resource_summary.json", resources)
        manifest.update(
            technical_status="PASS",
            completed_at_utc=_utc(),
            wall_time_seconds=time.monotonic() - campaign_started,
            one_percent_regression=regression,
            resource_summary=resources,
            downstream_manifest={
                "path": str((formal_task / "task_manifest.json").resolve()),
                "sha256": _sha256(formal_task / "task_manifest.json"),
            },
        )
        manifest["output_hashes"] = {
            str(path.relative_to(args.output)).replace("\\", "/"): _sha256(path)
            for path in sorted(args.output.rglob("*"))
            if path.is_file() and path != manifest_path
        }
        _write_json(manifest_path, manifest)
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        manifest.update(
            technical_status="FAIL",
            failed_at_utc=_utc(),
            wall_time_seconds=time.monotonic() - campaign_started,
            error=reason,
            resource_summary=_resource_summary(resource_path),
        )
        _write_json(manifest_path, manifest)
        _write_failure_visualization(
            output=args.output,
            resource_path=resource_path,
            palette_path=args.palette,
            reason=reason,
        )
        raise

    print(
        json.dumps(
            {"technical_status": "PASS", "output": str(args.output)},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OrderedV32TaskError, v31.V3TaskError, v32.V32TaskError) as error:
        print(f"TECHNICAL FAIL: {error}", file=sys.stderr)
        raise SystemExit(2)
