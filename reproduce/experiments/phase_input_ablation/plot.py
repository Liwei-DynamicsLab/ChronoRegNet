"""Verify Figure S7 and redraw the six fixed-density panels without a model fit."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from prepare import HASHES, PROTOCOL, ROOT, verify


SPEC = PROTOCOL["figure"]
ARMS = ("Direct ZT", "ClockVAE", "True phase")
LABELS = ("Precision [%]", "Recall [%]", r"$F_{0.1}$ [%]", "MAE", "MedAE", "RMSE")


def values(table):
    indices = ["panel", "scope", "density", "arm"]
    grid = pd.MultiIndex.from_product(
        [list(SPEC["panel_metrics"]), SPEC["scopes"], SPEC["densities"], ARMS], names=indices)
    data = table.set_index(indices, verify_integrity=True)
    if len(data) != 108 or not grid.isin(data.index).all():
        raise ValueError("Expected 108 unique combinations of panel, scope, density and arm")
    data = data.loc[grid]
    if not np.isfinite(data[PROTOCOL["ct_order"] + ["macro", "display"]]).all().all():
        raise ValueError("S7 contains a missing or nonfinite value")
    expected = data[PROTOCOL["ct_order"]].to_numpy().mean(axis=1)
    scale = np.repeat([100, 100, 100, 1, 1, 1], 18)
    if (not np.array_equal(data.metric, np.repeat(list(SPEC["panel_metrics"].values()), 18))
            or not np.array_equal(data.multiplier, scale)
            or not np.allclose(data.macro, expected, atol=1e-11, rtol=0)
            or not np.allclose(data.display, scale * data.macro, atol=1e-12, rtol=0)):
        raise ValueError("S7 metric, CT average or plotted scale differs from the protocol")
    heights = data.display.to_numpy().reshape(6, 2, 3, 3)
    if (heights < 0).any() or (heights >= np.array(SPEC["bounds"])[:, None, None, None]).any():
        raise ValueError("S7 values outside the plotted range")
    return heights


def draw(heights):
    palette = ROOT.parents[2] / "src/chronoregnet/_execution/palette.json"
    colors = json.loads(palette.read_text(encoding="utf-8"))["palette"]
    swatches = [colors[role] for role in SPEC["palette_roles"]]
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.linewidth": .7, "axes.edgecolor": "#4A5965"}):
        fig = plt.figure(figsize=(8.4, 6.7), facecolor="white")
        grid = fig.add_gridspec(2, 3, left=.10, right=.985, top=.88, bottom=.065,
                                wspace=.24, hspace=.42)
        handles = [Patch(facecolor=c, label=arm) for c, arm in zip(swatches, ARMS)]
        fig.legend(handles=handles, loc="upper center", frameon=False, ncol=3)
        centers = np.arange(3)
        for i, (panel, label) in enumerate(zip(SPEC["panel_metrics"], LABELS)):
            pair = grid[i // 3, i % 3].subgridspec(2, 1, hspace=.14)
            for j, scope in enumerate(SPEC["scopes"]):
                ax = fig.add_subplot(pair[j], facecolor="#F7F8FA")
                for k, color in enumerate(swatches):
                    ax.bar(centers + .275 * (k - 1), heights[i, j, :, k], width=.24, color=color)
                ax.set_ylim(0, SPEC["bounds"][i])
                ax.set_yticks([0, float(SPEC["ticks"][i])], labels=["0", SPEC["ticks"][i]])
                ax.set_xticks(centers, labels=[f"{d:g}%" for d in np.array(SPEC["densities"]) * 100])
                ax.tick_params(axis="x", length=0, labelbottom=j == 1)
                if i % 3 == 0:
                    ax.set_ylabel(scope)
                if not j:
                    ax.set_title(label, fontsize=11, weight="bold", pad=6)
                    ax.text(-.23, 1.08, panel.upper(), transform=ax.transAxes, fontsize=12, weight="bold")
        return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for the redraw")
    args = parser.parse_args()
    source = ROOT / "source_data.csv"
    verify(source, HASHES["figure_sources"][source.name])
    heights = values(pd.read_csv(source, float_precision="round_trip"))
    fig = draw(heights)
    args.output.mkdir(parents=True, exist_ok=False)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(args.output / f"figure_{SPEC['id'].lower()}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
