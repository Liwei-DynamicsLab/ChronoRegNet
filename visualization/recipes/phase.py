"""Draw single-cell phase panels from precomputed coordinates and predictions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from common import P, save, style


HOURS = np.arange(0, 24, 4)
ZT = [P["zeitgeber_time"][f"ZT{h}"] for h in HOURS]
PHASE = LinearSegmentedColormap.from_list("circadian", ZT + ZT[:1], N=512)
INK = P["palette"]["gray_dark"]
GRID = P["palette"]["gray_light"]


def column(frame, key):
    if key not in frame:
        raise ValueError(f"Missing column {key!r}. Available columns: {', '.join(frame.columns)}")
    v = pd.to_numeric(frame[key], errors="raise").to_numpy(dtype=float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError(f"Column {key!r} must contain finite numbers for every observation.")
    return v


def embedding(frame, args):
    x, y = column(frame, args.x), column(frame, args.y)
    h = column(frame, args.phase) % 24
    fig, ax = plt.subplots(figsize=(4.25, 3.8), layout="constrained")
    img = ax.scatter(x, y, c=h, s=args.size, cmap=PHASE, vmin=0, vmax=24,
                     linewidths=0, alpha=0.85, rasterized=not args.vector_points)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set(xlabel=f"{args.axes} 1", ylabel=f"{args.axes} 2", xticks=[], yticks=[])
    ax.margins(0.04)
    bar = fig.colorbar(img, ax=ax, orientation="horizontal", shrink=0.85,
                       aspect=28, pad=0.045, ticks=np.arange(0, 25, 4))
    bar.set_label(args.phase_label)
    bar.outline.set_visible(False)
    return fig


def scatter(frame, args):
    x, y = column(frame, args.truth) % 24, column(frame, args.pred) % 24
    zt = column(frame, args.zt) % 24
    if not np.isin(zt, HOURS).all():
        raise ValueError("Sampling ZT must be one of 0, 4, 8, 12, 16 or 20 hours.")
    fig, ax = plt.subplots(figsize=(4.3, 4.35), layout="constrained")
    ax.plot([0, 24], [0, 24], color=INK, lw=0.9, ls="--", zorder=1)
    colors = np.asarray(ZT)[(zt / 4).astype(int)]
    ax.scatter(x, y, c=colors, s=args.size, linewidths=0, alpha=0.55,
               rasterized=not args.vector_points, zorder=2)
    ticks = np.arange(0, 25, 4)
    ax.set(xlim=(0, 24), ylim=(0, 24), xticks=ticks, yticks=ticks,
           xlabel="True phase (h)", ylabel="Predicted phase (h)")
    ax.set_box_aspect(1)
    handles = [Line2D([], [], ls="", marker="o", ms=6, markeredgewidth=0,
                      color=c, label=f"ZT{h}") for h, c in zip(HOURS, ZT) if h in zt]
    ax.legend(handles=handles, ncol=min(3, len(handles)), loc="lower center",
              bbox_to_anchor=(0.5, 1.01), frameon=False, handlelength=0.8,
              columnspacing=1.3, handletextpad=0.35, borderaxespad=0)
    return fig


def errors(frame, args):
    truth = column(frame, args.truth)
    series = [(args.label, args.pred)]
    for other in args.also:
        label, sep, name = other.partition("=")
        if not (label and sep and name):
            raise ValueError("Supply additional predictions as --also Label=column")
        series.append((label, name))
    if len({k for k, _ in series}) != len(series) or len(series) > 6:
        raise ValueError("Use up to six distinct series labels.")
    fig, ax = plt.subplots(figsize=(4.6, 3.35), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set(xlim=(0, 12), xticks=np.arange(0, 13, 2), xlabel="Absolute circular error (h)")
    for i, (label, name) in enumerate(series):
        err = np.abs((column(frame, name) - truth + 12) % 24 - 12)
        color = P["benchmark_method"].get(label, P["palette"][f"C{i + 1}"])
        if args.kind == "density":
            height, edges = np.histogram(err, bins=args.bins, range=(0, 12), density=True)
            ax.stairs(height, edges, color=color, fill=True, alpha=0.12)
            ax.stairs(height, edges, color=color, linewidth=1.5, label=label)
            ax.set(ylabel="Density (1/h)", ylim=(0, None))
        else:
            x = np.r_[0, np.sort(err), 12]
            y = np.r_[0, np.arange(1, len(err) + 1) * (100 / len(err)), 100]
            ax.step(x, y, where="post", color=color, linewidth=1.65, label=label)
            ax.set(ylim=(0, 100), yticks=np.arange(0, 101, 20), ylabel="Cells within error (%)")
    if len(series) > 1:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False,
                  ncol=min(3, len(series)), columnspacing=1, borderaxespad=0)
    return fig


def ring(frame, args):
    h = column(frame, args.phase) % 24
    n = args.bins
    counts, edges = np.histogram((h + 12 / n) % 24, bins=n, range=(0, 24))
    centers = edges[:-1] * np.pi / 12
    fig, ax = plt.subplots(figsize=(3.85, 3.85), subplot_kw={"projection": "polar"},
                          layout="constrained")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetagrids(HOURS * 15, [f"{h} h" for h in HOURS])
    ax.set_axisbelow(True)
    ax.spines["polar"].set_visible(False)
    ax.grid(color=GRID, lw=0.7)
    share = counts * 100.0 / len(h)
    ax.bar(centers, share, width=2 * np.pi / n, color=PHASE(centers / (2 * np.pi)),
           edgecolor="white", linewidth=0.65)
    limit = share.max() * 1.12
    ticks = MaxNLocator(nbins=3).tick_values(0, limit)
    ax.set_ylim(0, limit)
    ax.set_yticks(ticks[(ticks > 0) & (ticks <= limit)])
    ax.yaxis.set_major_formatter("{x:g}%")
    for label in ax.get_yticklabels():
        label.set_bbox(dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.set_xlabel(args.phase_label, labelpad=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["embedding", "scatter", "density", "cdf", "ring"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", default="pred_h")
    parser.add_argument("--phase-label", default="Circadian phase (h)")
    parser.add_argument("--x", default="encoder_joint_umap1")
    parser.add_argument("--y", default="encoder_joint_umap2")
    parser.add_argument("--axes", default="UMAP")
    parser.add_argument("--truth", default="true_h")
    parser.add_argument("--pred", default="pred_h")
    parser.add_argument("--zt", default="sample_zt")
    parser.add_argument("--label", default="Prediction")
    parser.add_argument("--also", action="append", default=[], metavar="LABEL=COLUMN")
    parser.add_argument("--size", type=float, default=2.5, help="Marker area in square points")
    parser.add_argument("--vector-points", action="store_true")
    parser.add_argument("--bins", type=int, default=48)
    args = parser.parse_args()
    if not np.isfinite(args.size) or args.size <= 0 or args.bins < 1:
        parser.error("--size must be positive and --bins must be at least 1.")
    if args.also and args.kind not in ("density", "cdf"):
        parser.error("--also applies to density and cdf only.")
    frame = pd.read_csv(args.input, sep="\t" if args.input.suffix.lower() == ".tsv" else ",")
    plots = dict(embedding=embedding, scatter=scatter, density=errors, cdf=errors, ring=ring)
    with style():
        fig = plots[args.kind](frame, args)
        save(fig, args.output, args.input)
        plt.close(fig)


if __name__ == "__main__":
    main()
