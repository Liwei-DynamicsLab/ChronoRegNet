"""Render a Scheme 2 V3.2 threshold checkpoint from recorded source data only."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable


ZT_HOURS = (0, 4, 8, 12, 16, 20)
RECALL_CAP = 0.3


class RenderError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RenderError(f"cannot read JSON: {path}") from error
    if not isinstance(value, dict):
        raise RenderError(f"JSON must contain an object: {path}")
    return value


def _read_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as error:
        raise RenderError(f"cannot read source data: {path}") from error
    required = {"precision", "recall", "prevalence", "ZT"}
    if not rows:
        raise RenderError(f"source data is empty: {path}")
    if not required.issubset(rows[0]):
        raise RenderError(f"source data lacks columns {sorted(required)}: {path}")
    try:
        for row in rows:
            for name in ("precision", "recall", "prevalence"):
                value = float(row[name])
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise RenderError(f"{name} must be finite and in [0, 1]: {path}")
    except (TypeError, ValueError) as error:
        raise RenderError(f"source data contains non-numeric curve values: {path}") from error
    if len({float(row["prevalence"]) for row in rows}) != 1:
        raise RenderError(f"source data mixes evaluation universes: {path}")
    return rows


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Render a V3.2 threshold checkpoint from frozen source_data.csv."
    )
    result.add_argument("--source-data", type=Path, required=True)
    result.add_argument("--method-id", required=True)
    result.add_argument("--cell-type", required=True)
    result.add_argument("--selection-policy", choices=("global_rms", "per_zt"), required=True)
    result.add_argument("--palette", type=Path, required=True)
    result.add_argument("--method-colors", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    for path, label in (
        (args.source_data, "source data"),
        (args.palette, "palette"),
        (args.method_colors, "method colors"),
    ):
        if not path.is_file():
            raise RenderError(f"missing {label}: {path}")

    rows = _read_rows(args.source_data)
    for row in rows:
        for name in ("method_id", "cell_type"):
            if name in row and row[name] != getattr(args, name):
                raise RenderError(f"source data {name} differs from the requested panel")
        if args.selection_policy == "per_zt":
            try:
                hour = float(row["ZT"])
            except ValueError as error:
                raise RenderError("per-ZT source rows require numeric ZT") from error
            if hour not in ZT_HOURS:
                raise RenderError(f"unregistered ZT: {row['ZT']}")
        elif row["ZT"].strip():
            raise RenderError("Global source rows must not contain per-ZT curves")
    palette = _read_json(args.palette)
    zt_colors = palette.get("zeitgeber_time")
    if not isinstance(zt_colors, dict):
        raise RenderError(f"palette lacks zeitgeber_time colors: {args.palette}")
    method_palette = _read_json(args.method_colors)
    methods = method_palette.get("methods")
    if not isinstance(methods, dict) or args.method_id not in methods:
        raise RenderError(f"method color is not registered for {args.method_id}")

    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RenderError("matplotlib is required in the plotting runtime") from error

    args.output.mkdir(parents=True, exist_ok=True)
    svg = args.output / "checkpoint_figure.svg"
    png = args.output / "checkpoint_figure.png"
    if svg.exists() or png.exists() or (args.output / "checkpoint_figure.pdf").exists():
        raise RenderError(f"refusing to overwrite checkpoint figures in {args.output}")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    figure, axis = plt.subplots(figsize=(5.2, 3.9), facecolor="white")
    axis.set_facecolor("white")
    if args.selection_policy == "global_rms":
        axis.plot(
            [float(row["recall"]) for row in rows],
            [float(row["precision"]) for row in rows],
            color=str(methods[args.method_id]),
            linewidth=1.5,
            label="Global",
        )
    else:
        for hour in ZT_HOURS:
            subset = [row for row in rows if row["ZT"].strip() and int(float(row["ZT"])) == hour]
            if not subset:
                raise RenderError(f"source data lacks ZT{hour} curve rows")
            color_key = f"ZT{hour}"
            if color_key not in zt_colors:
                raise RenderError(f"palette lacks {color_key}")
            axis.plot(
                [float(row["recall"]) for row in subset],
                [float(row["precision"]) for row in subset],
                color=str(zt_colors[color_key]),
                linewidth=1.2,
                label=color_key,
            )

    axis.axhline(
        float(rows[0]["prevalence"]),
        color="#9A9A9A",
        linewidth=0.7,
        linestyle="--",
    )
    axis.set_xlim(0.0, RECALL_CAP)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(f"{args.method_id} · {args.cell_type}")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, fontsize=7, ncol=3 if args.selection_policy == "per_zt" else 1)
    figure.tight_layout()
    figure.savefig(svg, bbox_inches="tight", facecolor="white")
    figure.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(args.output / "checkpoint_figure.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)

    print(json.dumps({"technical_status": "PASS", "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RenderError as error:
        print(f"TECHNICAL FAIL: {error}", file=sys.stderr)
        raise SystemExit(2)
