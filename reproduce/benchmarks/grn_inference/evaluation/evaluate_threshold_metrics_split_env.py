"""Run V3.2 threshold metrics with separate numeric and plotting runtimes."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import evaluate_threshold_metrics as v31


RELEASE_ID = "scheme2-formal-v3-contract-20260827-v2"


class RuntimeSplitError(RuntimeError):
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
        raise RuntimeSplitError(f"JSON must contain an object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _external_plotter(
    rows: Sequence[dict[str, Any]],
    *,
    method_id: str,
    cell_type: str,
    selection_policy: str,
    palette: dict[str, Any],
    method_color: str,
    output: Path,
    plot_python: Path,
    renderer: Path,
    palette_path: Path,
    method_colors_path: Path,
) -> None:
    del rows, palette, method_color
    command = [
        str(plot_python),
        str(renderer),
        "--source-data",
        str(output / "source_data.csv"),
        "--method-id",
        method_id,
        "--cell-type",
        cell_type,
        "--selection-policy",
        selection_policy,
        "--palette",
        str(palette_path),
        "--method-colors",
        str(method_colors_path),
        "--output",
        str(output),
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeSplitError(
            f"external plotting runtime failed with exit code {completed.returncode}"
        )
    for name in ("checkpoint_figure.svg", "checkpoint_figure.png"):
        if not (output / name).is_file():
            raise RuntimeSplitError(f"plotting runtime did not create {name}")


def _split_parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(add_help=False)
    result.add_argument("--plot-python", type=Path, required=True)
    result.add_argument(
        "--renderer",
        type=Path,
        default=Path(__file__).with_name("render_threshold_checkpoint.py"),
    )
    return result


def _refresh_manifests(
    *,
    output: Path,
    plot_python: Path,
    renderer: Path,
) -> None:
    visualization = output / "visualization"
    figure_path = visualization / "figure_manifest.json"
    figure = _read_json(figure_path)
    figure.update(
        source_release_id=RELEASE_ID,
        runtime_split={
            "numeric_runtime": str(Path(sys.executable).resolve()),
            "plot_runtime": str(plot_python.resolve()),
            "reason": "circagrn_benchmark core and matplotlib are pinned in separate Python environments",
        },
        plotting_code={"path": str(renderer.resolve()), "sha256": _sha256(renderer)},
        numeric_wrapper={"path": str(Path(__file__).resolve()), "sha256": _sha256(Path(__file__))},
    )
    _write_json(figure_path, figure)

    manifest_path = output / "threshold_metrics_manifest.json"
    manifest = _read_json(manifest_path)
    manifest.update(
        source_release_id=RELEASE_ID,
        runtime_split={
            "numeric_runtime": str(Path(sys.executable).resolve()),
            "plot_runtime": str(plot_python.resolve()),
            "wrapper": {"path": str(Path(__file__).resolve()), "sha256": _sha256(Path(__file__))},
            "renderer": {"path": str(renderer.resolve()), "sha256": _sha256(renderer)},
        },
    )
    manifest["output_hashes"] = {
        str(path.relative_to(output)).replace("\\", "/"): _sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != manifest_path
    }
    _write_json(manifest_path, manifest)


def main(argv: Iterable[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    split_args, remaining = _split_parser().parse_known_args(raw)
    for path, label in (
        (split_args.plot_python, "plotting Python"),
        (split_args.renderer, "V3.2 renderer"),
    ):
        if not path.is_file():
            raise RuntimeSplitError(f"missing {label}: {path}")

    numeric_args = v31.parser().parse_args(remaining)
    original_plotter = v31._plot_checkpoint

    def plotter(
        rows: Sequence[dict[str, Any]],
        *,
        method_id: str,
        cell_type: str,
        selection_policy: str,
        palette: dict[str, Any],
        method_color: str,
        output: Path,
    ) -> None:
        _external_plotter(
            rows,
            method_id=method_id,
            cell_type=cell_type,
            selection_policy=selection_policy,
            palette=palette,
            method_color=method_color,
            output=output,
            plot_python=split_args.plot_python,
            renderer=split_args.renderer,
            palette_path=numeric_args.palette,
            method_colors_path=numeric_args.method_colors,
        )

    v31._plot_checkpoint = plotter
    try:
        result = v31.main(remaining)
    finally:
        v31._plot_checkpoint = original_plotter
    if result != 0:
        return result
    _refresh_manifests(
        output=numeric_args.output,
        plot_python=split_args.plot_python,
        renderer=split_args.renderer,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeSplitError, v31.ThresholdMetricError) as error:
        print(f"TECHNICAL FAIL: {error}", file=sys.stderr)
        raise SystemExit(2)
