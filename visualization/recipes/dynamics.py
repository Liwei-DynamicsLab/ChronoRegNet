"""Plot expression profiles, signed weights or two fixed-layout snapshots."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from common import P, save, style

C = P["palette"]
POS, NEG = P["semantic"]["activation"], P["semantic"]["repression"]
INK = "#20384B"
EXPR = "expression_log2_cpm_plus_1"
COUNT = "activity_log2_target_count_plus_1"


def require(d, columns):
    absent = set(columns) - set(d)
    if absent:
        raise ValueError("Missing columns: " + ", ".join(sorted(absent)))
    if d.empty or d[columns].isna().any().any():
        raise ValueError("Empty selection or missing values in required fields.")


def load(args):
    d = pd.read_csv(args.input, encoding="utf-8-sig", keep_default_na=False)
    identifiers = ["tf"] if args.kind == "curves" else ["tf", "target"]
    require(d, identifiers + ["phase_hour"])
    if args.cell_type:
        require(d, ["cell_type"])
        d = d[d.cell_type == args.cell_type].copy()
    if "cell_type" in d and d.cell_type.nunique() > 1:
        raise ValueError("Select a single cell type with --cell-type.")
    for col in identifiers:
        d[col] = d[col].astype(str).str.strip()
        if d[col].eq("").any():
            raise ValueError(f"Empty identifier in {col}.")
    if args.tfs:
        if set(args.tfs) - set(d.tf):
            raise ValueError("Requested TF not found in the selected table.")
        d = d[d.tf.isin(args.tfs)].copy()
    if args.kind == "curves" and COUNT not in d:
        require(d, ["target_count"])
        counts = pd.to_numeric(d.target_count)
        if (counts < 0).any() or (counts % 1 != 0).any():
            raise ValueError("target_count must contain nonnegative integers.")
        d[COUNT] = np.log2(counts + 1)
    values = ["phase_hour"] + ([EXPR, COUNT] if args.kind == "curves" else ["signed_weight"])
    require(d, values)
    d[values] = d[values].apply(pd.to_numeric)
    if not np.isfinite(d[values].to_numpy()).all():
        raise ValueError("Non-finite numeric input.")
    if not ((d.phase_hour >= 0) & (d.phase_hour < 24)).all():
        raise ValueError("Use [0, 24) hours without duplicating phase zero at 24.")
    if d.duplicated(identifiers + ["phase_hour"]).any():
        raise ValueError("Duplicate measurements. Select one condition and threshold.")
    if args.kind != "network":
        h = np.sort(d.phase_hour.unique())
        if len(h) < 3 or not np.allclose(h, np.arange(len(h)) * 24 / len(h)):
            raise ValueError("Provide a uniform phase grid starting at 0 h.")
        if not d.groupby(identifiers).size().eq(len(h)).all():
            raise ValueError("A profile is missing one or more phases.")
    return d


def spread(values):
    """Maintain the visual ordering of line ends while separating labels."""
    n = len(values)
    order = np.argsort(values, kind="stable")
    y = np.sort(values)
    for i in range(1, n):
        y[i] = max(y[i], y[i - 1] + .092)
    y[-1] = min(y[-1], .97)
    for i in range(n - 2, -1, -1):
        y[i] = min(y[i], y[i + 1] - .092)
    return y[np.argsort(order)]


def curves(d, args):
    blocks = [(None, d)]
    if "tf_subgroup" in d and d.tf_subgroup.nunique() > 1:
        if d.groupby("tf").tf_subgroup.nunique().max() > 1:
            raise ValueError("A TF belongs to multiple subgroups.")
        blocks = list(d.groupby("tf_subgroup", sort=False))
    if any(frame.tf.nunique() > 8 for _, frame in blocks):
        raise ValueError("Use --tfs to show up to eight TFs per subgroup.")
    fig, axes = plt.subplots(len(blocks), 2, figsize=(8, 3.2 * len(blocks)),
                             squeeze=False, layout="constrained")
    for pair, (group, frame) in zip(axes, blocks):
        ids = [i for i in (args.tfs or frame.tf.unique()) if i in set(frame.tf)]
        for ax, key, title, label in zip(pair, [EXPR, COUNT], ["TF expression", "Retained targets"],
                                         ["log$_2$(CPM + 1)", "log$_2$(count + 1)"]):
            df = frame.pivot(index="phase_hour", columns="tf", values=key)[ids]
            ax.axvspan(12, 24, color=C["gray_light"], lw=0, zorder=0)
            ax.set(xlim=(0, 24), xticks=[0, 6, 12, 18, 24], xlabel="Phase (h)", ylabel=label)
            ax.set_title(title if not group else f"{group} · {title}", fontsize=10, weight="bold")
            ax.margins(y=.09)
            colors = [C[f"C{i+1}"] for i in range(len(ids))]
            if "display_color" in frame:
                colors = frame.groupby("tf").display_color.first().loc[ids].tolist()
            for tf, color in zip(ids, colors):
                ax.plot([*df.index, 24], [*df[tf], df[tf].iloc[0]], color=color, lw=1.55)
            lo, hi = ax.get_ylim()
            if lo < 0 <= df.to_numpy().min():
                lo = 0
                ax.set_ylim(lo, hi)
            tips = (df.iloc[0].to_numpy() - lo) / (hi - lo)
            for name, color, start, end in zip(ids, colors, tips, spread(tips)):
                ax.plot([1, 1.055], [start, end], transform=ax.transAxes,
                        color=color, lw=.85, clip_on=False)
                ax.text(1.068, end, name, va="center", transform=ax.transAxes,
                        fontsize=8.5, color=color, weight="bold")
    return fig


def heatmap(d, args):
    if "heatmap_row_order" in d:
        d = d.sort_values("heatmap_row_order", kind="stable")
    idx = pd.MultiIndex.from_frame(d[["tf", "target"]].drop_duplicates())
    table = d.pivot(index=["tf", "target"], columns="phase_hour", values="signed_weight").loc[idx]
    weights = table.to_numpy(float)
    limits = np.abs(weights).max(axis=1, keepdims=True)
    z = weights / np.where(limits > 0, limits, 1)
    n = len(idx)
    names = not args.hide_labels and n <= 40
    fig, ax = plt.subplots(figsize=(6.1, max(3.0, .192 * n + 1.45) if names else 5.8),
                           layout="constrained")
    cmap = LinearSegmentedColormap.from_list("signed", [NEG, "white", POS], N=257)
    image = ax.imshow(z, cmap=cmap, vmin=-1, vmax=1, aspect="auto", interpolation="nearest",
                      extent=(0, 24, n, 0))
    ax.set(xlabel="Phase (h)", xticks=[0, 6, 12, 18, 24])
    ax.set_yticks(np.arange(n) + .5 if names else [])
    if names:
        ax.set_yticklabels([f"{a} → {b}" for a, b in idx], fontsize=8)
        if "edge_subgroup" in d:
            groups = d.groupby(["tf", "target"]).edge_subgroup.first().loc[idx]
            if groups.str.lower().str.startswith("dark").any():
                ax.set_title("Gray label background indicates dark dominance", fontsize=9,
                             weight="normal", loc="left")
            for text, group in zip(ax.get_yticklabels(), groups):
                if str(group).lower().startswith("dark"):
                    text.set_bbox(dict(fc=C["gray_light"], edgecolor="none", pad=.65))
    else:
        ax.set_ylabel(f"TF–target relationships (n = {n:,})")
    ax.tick_params(axis="y", length=0)
    ax.axvline(12, lw=.6, color=INK, alpha=.4, ls="--")
    bar = fig.colorbar(image, ax=ax, ticks=[-1, 0, 1], shrink=.72, aspect=24, pad=.045)
    bar.set_label("Row-scaled signed weight")
    bar.outline.set_visible(False)
    return fig


def network(d, args):
    phases = args.phases
    if len(set(phases)) < 2 or not set(phases).issubset(d.phase_hour):
        raise ValueError("Specify two distinct phase values present in the table.")
    pairs = d[d.phase_hour.isin(phases)].pivot(index=["tf", "target"], columns="phase_hour",
                                               values="signed_weight")[phases]
    if pairs.isna().any().any():
        raise ValueError("Both phases must have the same edges. Do not impute missing edges as zero.")
    tfs, targets = [list(pairs.index.get_level_values(k).unique()) for k in (0, 1)]
    if len(tfs) > 6 or len(targets) > 16:
        raise ValueError("Provide a smaller subnetwork with up to 6 TFs and 16 targets.")
    def ring(names, radius, offset=0):
        theta = np.pi / 2 + offset - np.arange(len(names)) * 2 * np.pi / len(names)
        return dict(zip(names, np.c_[np.cos(theta), np.sin(theta)] * radius))

    centers = ring(tfs, .35 if len(tfs) > 1 else 0, np.pi / max(4, len(targets)))
    outer = ring(targets, 1)
    top = np.abs(pairs.to_numpy()).max() or 1
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.7))
    fig.subplots_adjust(bottom=.14, top=.9, left=.012, right=.988, wspace=.04)
    for ax, phase in zip(axes, phases):
        ax.set(xlim=(-1.43, 1.43), ylim=(-1.22, 1.22), aspect="equal")
        ax.axis("off")
        ax.set_title(f"Phase {phase:g} h", fontsize=11, weight="bold")
        for (tf, target), value in pairs[phase].items():
            if value == 0:
                continue
            ax.annotate("", xy=outer[target], xytext=centers[tf], zorder=1,
                        arrowprops=dict(arrowstyle="-|>", shrinkA=12, shrinkB=5.5,
                                        color=POS if value > 0 else NEG, alpha=.84,
                                        lw=3 * abs(value) / top, mutation_scale=9))
        for name, xy in centers.items():
            ax.text(*xy, name, ha="center", va="center", fontsize=8.5, weight="bold",
                    bbox=dict(boxstyle="round,pad=.32", fc=INK, ec="white"), color="white")
        for name, xy in outer.items():
            ax.scatter(*xy, s=66, facecolor="white", edgecolor=INK, lw=1.2, zorder=2)
            align = "center" if abs(xy[0]) < .1 else ("left" if xy[0] > 0 else "right")
            ax.text(*(xy * 1.12), name, va="center", ha=align, fontsize=8.5, color=INK)
    keys = [Line2D([], [], color=color, lw=2, label=name) for color, name in
            [(POS, "Positive weight"), (NEG, "Negative weight")]]
    fig.legend(handles=keys, loc="lower center", ncol=2, frameon=False, fontsize=9,
               title="Edge width scales with |weight| across both phases", title_fontsize=9)
    return fig


def main():
    functions = {"curves": curves, "heatmap": heatmap, "network": network}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=functions)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell-type")
    parser.add_argument("--tfs", nargs="+")
    parser.add_argument("--phases", nargs=2, type=float, default=[6, 18])
    parser.add_argument("--hide-labels", action="store_true")
    args = parser.parse_args()
    if args.tfs and len(set(args.tfs)) != len(args.tfs):
        parser.error("Duplicate TF names.")
    with style():
        fig = functions[args.kind](load(args), args)
        save(fig, args.output, args.input)
        plt.close(fig)


if __name__ == "__main__":
    main()
