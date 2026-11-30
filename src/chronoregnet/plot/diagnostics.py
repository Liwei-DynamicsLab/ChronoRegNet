"""Render training history and phase diagnostics from recorded source tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _palette():
    path = Path(__file__).resolve().parents[1] / "_execution/palette.json"
    return json.loads(path.read_text(encoding="utf-8")), path


def _style():
    return matplotlib.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def history_figure(table: pd.DataFrame, columns=("trn_loss", "val_loss"), *, epoch="epoch", reference=None):
    """Plot finite recorded losses; absent validation epochs remain gaps."""
    x = np.asarray(table[epoch], dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Epoch values must be finite, nonempty and strictly increasing")
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Specify distinct loss columns")
    palette, _ = _palette()
    colors = [palette["palette"][f"C{i}"] for i in range(1, 9)]
    series = [np.asarray(table[column], dtype=float) for column in columns]
    if any(np.isinf(y).any() or not np.isfinite(y).any() for y in series):
        raise ValueError("Each loss column needs finite observations and no infinite values")
    if reference is not None and not np.isfinite(reference):
        raise ValueError("Reference must be finite")
    with _style():
        fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
        for column, y, color in zip(columns, series, colors * (len(columns) // 8 + 1)):
            ax.plot(x, y, label=column, color=color, linewidth=1.5)
        if reference is not None:
            ax.axvline(reference, color="0.5", linestyle="--", label=f"Reference epoch {reference:g}")
        ax.set(xlabel="Epoch", ylabel="Recorded loss")
        ax.legend()
    return fig


def phase_figure(table: pd.DataFrame, *, predicted="predicted_phase_h", reference="reference_phase_h"):
    """Plot raw paired phases and wrapped errors, without orientation or calibration."""
    values = table[[predicted, reference]].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Phase pairs must be nonempty and finite")
    if (values < 0).any() or (values >= 24).any():
        raise ValueError("Phase values must be in hours within [0, 24)")
    prediction, truth = values.T
    error = (prediction - truth + 12) % 24 - 12
    palette, _ = _palette()
    with _style():
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
        points = axes[0].scatter(truth, prediction, c=truth, cmap="twilight", vmin=0, vmax=24,
                                 s=12, alpha=0.7, linewidths=0)
        axes[0].plot([0, 24], [0, 24], "--", color="0.5", linewidth=1)
        axes[0].set(xlim=(0, 24), ylim=(0, 24), xlabel="Reference phase (h)", ylabel="Predicted phase (h)")
        fig.colorbar(points, ax=axes[0], label="Reference phase (h)", ticks=[0, 6, 12, 18, 24])
        axes[1].hist(error, bins=np.linspace(-12, 12, 25), color=palette["palette"]["C5"])
        axes[1].axvline(0, linestyle="--", color="0.5", linewidth=1)
        axes[1].set(xlim=(-12, 12), xlabel="Wrapped phase error (h)", ylabel="Cells")
    return fig


def _file_record(path: Path):
    return {"name": path.name, "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("history", "phase"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--columns", nargs="+", default=["trn_loss", "val_loss"])
    parser.add_argument("--epoch-column", default="epoch")
    parser.add_argument("--reference-epoch", type=float)
    parser.add_argument("--predicted-column", default="predicted_phase_h")
    parser.add_argument("--reference-column", default="reference_phase_h")
    parser.add_argument("--seed", type=int, help="Source run seed, if known; plotting itself is deterministic")
    args = parser.parse_args(argv)
    table = pd.read_csv(args.input)
    if args.kind == "history":
        figure = history_figure(table, args.columns, epoch=args.epoch_column, reference=args.reference_epoch)
        claim = "Recorded training and validation losses across epochs; no acceptance threshold is inferred."
    else:
        figure = phase_figure(table, predicted=args.predicted_column, reference=args.reference_column)
        claim = "Paired phase agreement and wrapped errors; no phase alignment or recalibration is performed."
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        plt.close(figure)
        raise FileExistsError(f"Plot output must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    palette, palette_path = _palette()
    try:
        with _style():
            figure.savefig(output / "checkpoint_figure.svg")
            figure.savefig(output / "checkpoint_figure.png", dpi=300)
    finally:
        plt.close(figure)
    (output / "source_data.csv").write_bytes(args.input.read_bytes())
    manifest = {
        "schema_version": 1, "claim": claim,
        "decision": "REVIEW_REQUIRED", "input": _file_record(args.input),
        "plotting_code": _file_record(Path(__file__)),
        "palette_version": palette["palette_version"], "palette": _file_record(palette_path),
        "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "outputs": [_file_record(p) for p in sorted(output.iterdir()) if p.is_file()],
    }
    (output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    (output / "visual_qa_report.json").write_text(json.dumps({"status": "REVIEW_REQUIRED",
        "numeric_input_checked": True, "visual_inspection": "pending", "rows": len(table)}, indent=2), encoding="utf-8")
    (output / "decision.md").write_text(
        "# Diagnostic evidence\n\nException: this diagnostic has no prespecified scientific acceptance gate. "
        "It does not authorize a stage transition. Visual inspection and the run-specific scientific "
        "decision are required before acceptance.\n", encoding="utf-8")
    return 0
