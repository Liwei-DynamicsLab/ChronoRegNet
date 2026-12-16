"""Redraw the liver panel data in a compact layout, without model fitting."""
import argparse
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from verify import CELL_TYPES, MODES, curves, read


ROOT = Path(__file__).resolve().parents[3]
PALETTE = json.loads((ROOT / "src/chronoregnet/_execution/palette.json").read_text())["palette"]
COLORS = [PALETTE[f"C{i}"] for i in range(1, 7)]
SIGNED = LinearSegmentedColormap.from_list("signed", [COLORS[4], "white", COLORS[0]])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 9, "svg.fonttype": "none", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, output, name):
    for ext in ["svg", "png"]:
        fig.savefig(output / f"{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def subset(name, ct):
    df = read(name)
    return df[df.cell_type == ct]


def time_axis(ax):
    ax.set(xlim=(0, 24), xticks=np.arange(0, 25, 4), xlabel="Inferred phase (h)")
    ax.axvspan(12, 24, color=PALETTE["gray_light"], zorder=-1)


def heat(ax, data, title, atlas=False):
    w = curves(data)
    scale = data.cycle_max_abs.to_numpy() if atlas else np.abs(w).max(axis=1)
    im = ax.imshow(w / scale[:, None], cmap=SIGNED, vmin=-1, vmax=1, aspect="auto",
                   extent=(-.125, 23.875, len(data) + .5, .5), interpolation="nearest")
    ax.set(title=title, xlabel="Inferred phase (h)", xticks=np.arange(0, 24, 4))
    if atlas:
        ax.set_ylabel("Shared KLF10 target (row)")
    else:
        ax.set_yticks(np.arange(len(data)) + 1, data.tf + " → " + data.target, fontsize=8)
        for label, mode in zip(ax.get_yticklabels(), data.edge_subgroup):
            if mode == MODES[1]:
                label.set_color(PALETTE["gray_dark"])
    ax.figure.colorbar(im, ax=ax, shrink=.55, label="Row-scaled signed weight")


def expression(ct, core, output):
    prefix = "core_" if core else ""
    edges = subset(prefix + "edges", ct).sort_values("heatmap_row_order")
    traces = subset(prefix + "tf_curves", ct).sort_values("phase_hour")
    fig = plt.figure(figsize=(12, 8 if len(edges) > 18 else 6), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.25])
    fig.suptitle(f"{ct}   /   " + ("Core clock factors" if core else "Regulatory programs"))
    if core:
        colors = dict(zip(["Clock", "Arntl", "Npas2", "Nr1d1", "Nr1d2", "Rora"], COLORS))
    else:
        colors = subset("programs", ct).sort_values("display_index").set_index("tf").display_color.to_dict()
    for i, (key, label) in enumerate([("expression_log2_cpm_plus_1", "Expression   log2(CPM + 1)"),
                                     ("activity_log2_target_count_plus_1", "Retention   log2(count + 1)")]):
        ax = fig.add_subplot(grid[i, 0])
        for tf, color in colors.items():
            d = traces[traces.tf == tf]
            zero = i == 1 and d.target_count.max() == 0
            ax.plot(d.phase_hour, d[key], color=color, label=tf, ls="--" if zero else "-", lw=1.5)
        ax.set_title(label)
        time_axis(ax)
        ax.legend(ncol=4 if not core else 3, loc="upper center", bbox_to_anchor=(.5, -.24), fontsize=8)
    heat(fig.add_subplot(grid[:, 1]), edges, f"Signed weights for {len(edges)} edges")
    save(fig, output, prefix + "curves")


def overview(ct, output):
    density = subset("phase_density", ct)
    features = subset("programs", ct).sort_values("display_index")
    traces = subset("tf_curves", ct)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    fig.suptitle(f"{ct}   /   Inferred phase and TF programs")
    ax = axes[0, 0]
    for (zt, d), c in zip(density.groupby("ZT_group"), COLORS):
        ax.plot(d.phase_hour, d.density_per_hour, color=c, label=zt)
    time_axis(ax)
    ax.set_ylabel("Density per hour")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.22))
    ax = axes[0, 1]
    ax.scatter(features.dominant_peak_phase_h, features.program_contrast,
                     c=features.display_color, s=120 * features.program_strength_percentile)
    ax.axhline(0, color=PALETTE["gray_dark"], lw=.6, ls="--")
    time_axis(ax)
    ax.set(xlabel="Dominant phase (h)", ylabel="Program contrast",
           title="Point area represents strength percentile")
    for ax, mode in zip(axes[1], MODES):
        for row in features[features.tf_subgroup == mode].itertuples():
            d = traces[traces.tf == row.tf].sort_values("phase_hour")
            ax.plot(d.phase_hour, d.activity_smoothed_log2_target_count_plus_1,
                    color=row.display_color, label=row.tf)
        time_axis(ax)
        ax.set(title=mode, ylabel="Smoothed log2(count + 1)")
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.22))
    save(fig, output, "programs")


def snapshots(ct, output):
    data = read("layout_arrows") if ct == "Hep.PV" else subset("supplementary_networks", ct)
    tfs = sorted(data.tf.unique())
    targets = sorted(data.target.unique())
    colors = subset("programs", ct).set_index("tf").display_color.to_dict()
    left = dict(zip(tfs, np.linspace(.85, .15, len(tfs))))
    right = dict(zip(targets, np.linspace(.95, .05, len(targets))))
    n = data.phase_hour.nunique()
    fig, axes = plt.subplots(1, n, figsize=(3.7 * n, 4.3), layout="constrained")
    limit = data.signed_weight.abs().max()
    for ax, (hour, series) in zip(axes, data.groupby("phase_hour")):
        ax.set(xlim=(-.4, 1.65), ylim=(-.03, 1.03), title=f"{hour:g} h")
        ax.axis("off")
        for row in series.sort_values("representative").itertuples():
            color = COLORS[0] if row.signed_weight > 0 else COLORS[4]
            width = .7 + 2 * abs(row.signed_weight) / limit
            ax.annotate("", (1, right[row.target]), (0, left[row.tf]), arrowprops=dict(
                arrowstyle="->", color=color if row.representative else "#bbbbbb",
                lw=width if row.representative else .55, shrinkA=5, shrinkB=4))
        for name, y in left.items():
            ax.scatter(0, y, marker="h", c=colors[name], s=90)
            ax.text(-.07, y, name, ha="right", va="center")
        for name, y in right.items():
            ax.scatter(1, y, s=33, c=PALETTE["gray_dark"])
            ax.text(1.07, y, name, va="center")
    fig.suptitle(f"{ct}   /   Red positive, blue negative, gray context")
    save(fig, output, "network")


def enrichment(output):
    a, b, c = [read("ora_" + key) for key in "abc"]
    fig = plt.figure(figsize=(14, 13.5), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(grid[:, 0])
    a = a.sort_values(["cell_type", "mode", "term_name"]).reset_index(drop=True)
    colors = a["mode"].map(dict(zip(MODES, [COLORS[1], COLORS[4]])))
    ax.scatter(a.log2_odds_ratio, a.index, s=2 * a.overlap, c=colors)
    labels = [f"{r.cell_type} · {r.mode.split()[0]}\n{textwrap.fill(r.term_name, 40)}" for r in a.itertuples()]
    ax.set_yticks(a.index, labels, fontsize=7)
    ax.set(title="Displayed target enrichments", xlabel="log2(odds ratio)")
    ax.invert_yaxis()
    ax = fig.add_subplot(grid[0, 1])
    labels = [f"{ct}\n{mode.split()[0]}" for ct in CELL_TYPES for mode in MODES]
    terms = b.term_name.unique().tolist()
    visible = b[b.significant]
    x = [2 * CELL_TYPES.index(t) + MODES.index(m) for t, m in zip(visible.cell_type, visible["mode"])]
    y = [terms.index(t) for t in visible.term_name]
    pts = ax.scatter(x, y, c=visible.minus_log10_q, cmap="viridis", s=1.4 * visible.overlap,
                     edgecolors=np.where(visible.replicated_at_0p5_or_2pct, "black", "none"))
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(terms)), [textwrap.fill(term, 33) for term in terms], fontsize=7)
    ax.set_title("Reportable terms at 1% density")
    fig.colorbar(pts, ax=ax, label="-log10(q)", shrink=.65)
    ax = fig.add_subplot(grid[1, 1])
    for (ct, d), color in zip(c.groupby("cell_type"), COLORS):
        ax.scatter(d["score_Light dominant"], d["score_Dark dominant"], color=color,
                   alpha=.65, s=8 + 1.3 * d.max_overlap, label=ct)
    high = c.max_score.max() * 1.06
    ax.plot([0, high], [0, high], ls="--", color=PALETTE["gray_dark"])
    ax.axhline(-np.log10(.05), color=PALETTE["gray_dark"], lw=.6, ls=":")
    ax.axvline(-np.log10(.05), color=PALETTE["gray_dark"], lw=.6, ls=":")
    ax.set(xlabel="Light -log10(q)", ylabel="Dark -log10(q)", title="Separate tests against background")
    ax.legend(fontsize=8)
    save(fig, output, "enrichment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell-type", choices=CELL_TYPES, default="Hep.PV")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    overview(args.cell_type, args.output)
    expression(args.cell_type, False, args.output)
    expression(args.cell_type, True, args.output)
    snapshots(args.cell_type, args.output)
    if args.cell_type == "Hep.PV":
        fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
        atlas = read("atlas_targets")
        heat(ax, atlas[atlas.present_PV].sort_values("display_row"), "Hep.PV   /   Atlas overlap", atlas=True)
        save(fig, args.output, "atlas")
        enrichment(args.output)
