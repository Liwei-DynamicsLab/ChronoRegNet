"""Run one no-overwrite Scheme 2 V3.2 task with frozen split runtimes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import run_method_evaluation as v31


RELEASE_ID = "scheme2-formal-v3-contract-20260827-v2"


class V32TaskError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise V32TaskError(f"JSON must contain an object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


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
    return result


def _threshold_command_v32(
    args: argparse.Namespace,
    output: Path,
    *,
    plot_python: Path,
    renderer: Path,
) -> list[str]:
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
    command.extend(("--plot-python", str(plot_python), "--renderer", str(renderer)))
    return command


def _refresh_task_evidence(
    *,
    output: Path,
    core_python: Path,
    plot_python: Path,
    threshold_wrapper: Path,
    renderer: Path,
) -> None:
    runtime_split = {
        "numeric_runtime": str(core_python.resolve()),
        "plot_runtime": str(plot_python.resolve()),
        "task_wrapper": {"path": str(Path(__file__).resolve()), "sha256": _sha256(Path(__file__))},
        "threshold_wrapper": {
            "path": str(threshold_wrapper.resolve()),
            "sha256": _sha256(threshold_wrapper),
        },
        "renderer": {"path": str(renderer.resolve()), "sha256": _sha256(renderer)},
    }

    figure_path = output / "visualization" / "figure_manifest.json"
    figure = _read_json(figure_path)
    figure.update(source_release_id=RELEASE_ID, runtime_split=runtime_split)
    _write_json(figure_path, figure)

    manifest_path = output / "task_manifest.json"
    manifest = _read_json(manifest_path)
    manifest.update(source_release_id=RELEASE_ID, runtime_split=runtime_split)
    manifest["output_hashes"] = {
        str(path.relative_to(output)).replace("\\", "/"): _sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != manifest_path
    }
    _write_json(manifest_path, manifest)


def main(argv: Iterable[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--threshold-script" in raw:
        raise V32TaskError(
            "V3.2 forbids --threshold-script overrides; use the frozen --threshold-wrapper"
        )
    split_args, remaining = _split_parser().parse_known_args(raw)
    for path, label in (
        (split_args.plot_python, "plotting Python"),
        (split_args.threshold_wrapper, "V3.2 threshold wrapper"),
        (split_args.renderer, "V3.2 renderer"),
    ):
        if not path.is_file():
            raise V32TaskError(f"missing {label}: {path}")

    old_args = v31.parser().parse_args(
        [*remaining, "--threshold-script", str(split_args.threshold_wrapper)]
    )
    original_threshold_command = v31._threshold_command

    def threshold_command(args: argparse.Namespace, output: Path) -> list[str]:
        return _threshold_command_v32(
            args,
            output,
            plot_python=split_args.plot_python,
            renderer=split_args.renderer,
        )

    v31._threshold_command = threshold_command
    forwarded = [*remaining, "--threshold-script", str(split_args.threshold_wrapper)]
    try:
        result = v31.main(forwarded)
    finally:
        v31._threshold_command = original_threshold_command
    if result != 0:
        return result
    _refresh_task_evidence(
        output=old_args.output,
        core_python=old_args.core_python,
        plot_python=split_args.plot_python,
        threshold_wrapper=split_args.threshold_wrapper,
        renderer=split_args.renderer,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (V32TaskError, v31.V3TaskError) as error:
        print(f"TECHNICAL FAIL: {error}", file=sys.stderr)
        raise SystemExit(2)
