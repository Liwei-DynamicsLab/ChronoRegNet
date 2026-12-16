"""Compare phase inputs, benchmark ranks, or computing resources from a CSV."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from common import save, P, style, METHODS, ordered

LABELS = {
    "prediction_precision": "Precision", "gt_recall": "Recall", "f0_1": r"$F_{0.1}$",
    "mean_edge_mae": "MAE", "mean_edge_medae": "MedAE", "mean_edge_rmse": "RMSE",
    "average_precision_selection_score": "AP",
    "partial_aupr_recall_0_0p3_normalized": "pAUPR", "max_f0_1": r"Max $F_{0.1}$",
}
FIXED = list(LABELS)[:6]
RANKING = list(LABELS)[6:]
ARMS = ["Direct ZT", "ClockVAE", "True phase"]
PALETTE = P["palette"]


def unique(df, keys):
    if df.empty or df.duplicated(keys).any():
        raise ValueError(f"Expected one row per {keys}. Check scope and duplicate rows.")


def phase(df):
    df = df.loc[df.metric.isin(FIXED)].copy()
    unique(df, ["scope", "metric", "density", "arm"])
    scopes = ["Global", "ZT-resolved"]
    densities = sorted(df.density.unique())
    if set(df.arm) != set(ARMS) or set(df.scope) != set(scopes) or len(densities) != 3:
        raise ValueError("Expected three phase inputs and densities in both scopes.")
    if not np.allclose(df.display, df.macro * df.multiplier) or (df.display < 0).any():
        raise ValueError("Check display values, macro averages and multipliers.")
    colors = [PALETTE[k] for k in ("C7", "benchmark_box_blue", "benchmark_box_purple")]
    fig, axs = plt.subplots(2, 6, figsize=(13.8, 5.1), sharey="col")
    fig.subplots_adjust(left=.08, right=.99, top=.81, bottom=.14, wspace=.41, hspace=.3)
    for i, scope in enumerate(scopes):
        for j, metric in enumerate(FIXED):
            ax = axs[i, j]
            sub = df[(df.scope == scope) & (df.metric == metric)]
            vals = sub.pivot(index="density", columns="arm", values="display").reindex(
                index=densities, columns=ARMS)
            if not np.isfinite(vals.to_numpy()).all() or not (sub.multiplier == (100 if j < 3 else 1)).all():
                raise ValueError(f"Missing data or inconsistent scaling for {scope}, {metric}")
            x = np.arange(3)
            for k, arm in enumerate(ARMS):
                ax.bar(x + (k-1)*.25, vals[arm], width=.226, color=colors[k], label=arm)
            if not i:
                ax.set_title(LABELS[metric] + (" (%)" if j < 3 else ""), fontsize=11)
            if not j:
                ax.set_ylabel(scope, fontsize=11)
            ax.set_xticks(x, [f"{d*100:g}%" for d in densities])
            ax.tick_params(labelsize=9, labelleft=True, labelbottom=bool(i))
            ax.set_ylim(0, max(1e-8, 1.12*df.loc[df.metric == metric, "display"].max()))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.supxlabel("Selected fraction of candidate edges", fontsize=11, y=.025)
    return fig


def matrix(df):
    df = df[df.metric.isin(LABELS)].copy()
    unique(df, ["display_group", "public_method", "metric"])
    methods = list(ordered(df.public_method.unique().tolist()))
    groups = list(df.loc[df.metric.isin(FIXED), "display_group"].unique())
    groups += list(df.loc[df.metric.isin(RANKING), "display_group"].unique())
    n = len(methods)
    height = n * .26 + .73
    fig, axes = plt.subplots(len(groups), 1, figsize=(8.2, height*len(groups)+.7), squeeze=False)
    fig.subplots_adjust(left=.18, right=.975, top=.942, bottom=.092, hspace=.48)
    for ax, group in zip(axes[:, 0], groups):
        sub = df[df.display_group == group]
        rank_panel = sub.metric.isin(RANKING).all()
        metrics = RANKING if rank_panel else FIXED
        sub = sub.set_index(["public_method", "metric"])
        ax.set(xlim=(-.5, len(metrics)-.5), ylim=(n-.5, -.5))
        ax.set_xticks(range(len(metrics)), [LABELS[x] for x in metrics])
        ax.set_yticks(range(n), methods)
        ax.tick_params(top=False, bottom=False, left=False, labeltop=True,
                       labelbottom=False, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.text(-.02, 1.04, group, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, weight="bold")
        for i, method in enumerate(methods):
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color=PALETTE["gray_light"], alpha=.52)
            for j, metric in enumerate(metrics):
                rec = sub.loc[(method, metric)]
                score, rank = rec.display_normalized_performance, rec.endpoint_rank
                if pd.isna(score) or pd.isna(rank):
                    reason = rec.get("missing_reason", "")
                    if pd.isna(reason) or not str(reason).strip():
                        raise ValueError(f"Supply missing_reason for {method}, {metric}")
                    ax.scatter(j, i, s=18, color=PALETTE["gray_light"])
                    ax.text(j+.1, i, "NA", fontsize=8, va="center")
                    continue
                if not (0 <= score <= 1 and 1 <= rank <= n):
                    raise ValueError("Use fractional scores and the ranks of this panel.")
                cmap = plt.get_cmap("Blues" if rank_panel else ("Purples" if j < 3 else "RdPu"))
                color = cmap(.88 - .67*(rank - 1)/max(1, n-1))
                ax.scatter(j, i, s=18+150*score, color=color, edgecolors="#667585", linewidths=.45)
    keys = [Line2D([], [], marker="o", markersize=np.sqrt(18+150*x), linestyle="none",
                   markeredgecolor="#667585", markerfacecolor="white", label=f"{x:g}") for x in (0,.5,1)]
    fig.legend(handles=keys, title="Relative score", loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(.23,.006))
    fig.text(.68, .036, "Darker circles indicate higher rank", fontsize=9, ha="center")
    return fig


def resources(df, simulation, scope):
    df = df.loc[(df.simulation.astype(str) == str(simulation)) & (df.scope == scope)]
    unique(df, ["method", "metric"])
    methods = list(ordered(df.method.unique().tolist()))
    cols = {"wall_time_h": "Run time (h)", "peak_ram_gib": "Peak RAM (GiB)",
            "gpu_memory_mib": "Peak GPU memory (MiB)"}
    method_colors = {m: PALETTE["C"+str(i+1)] for i, m in enumerate(METHODS)}
    fig, axes = plt.subplots(1, 3, figsize=(11, max(3.1, .36*len(methods)+1.1)), sharey=True)
    fig.subplots_adjust(left=.136, bottom=.22, right=.98, top=.85, wspace=.18)
    notes = {}
    for ax, (metric, title) in zip(axes, cols.items()):
        sub = df.loc[df.metric == metric].set_index("method").loc[methods]
        numbers = pd.to_numeric(sub.plotted_value)
        if (numbers < 0).any() or np.isinf(numbers).any():
            raise ValueError("Resource usage must be finite and nonnegative.")
        top = max(1e-6, numbers.max()) if numbers.notna().any() else 1.
        for i, method in enumerate(methods):
            value = numbers[method]
            if pd.isna(value):
                rec = sub.loc[method]
                reason = str(rec.get("original_record_state", ""))
                if reason == "NA_CPU_ONLY" and metric == "gpu_memory_mib":
                    key, detail = "NA", "CPU only"
                else:
                    key = "NA*"
                    detail = str(rec.get("missing_reason", rec.get("source_status", reason)))
                    if detail in ("", "nan"):
                        raise ValueError(f"Missing reason for {method}, {metric}")
                    detail = detail.removeprefix("NA_").replace("_", " ").lower()
                notes.setdefault(key, set()).add(detail)
                ax.barh(i, top, .61, facecolor="white", edgecolor="#86959f", hatch="///", linewidth=.7)
                label, stop = key, top
            else:
                ax.barh(i, value, .61, color=method_colors.get(method, PALETTE["C5"]))
                label, stop = (f"{value:,.0f}" if metric=="gpu_memory_mib" else f"{value:.2f}"), value
            ax.text(stop+top*.025, i, label, va="center", fontsize=9)
        ax.set(xlim=(0,top*1.31), ylim=(len(methods)-.55,-.45))
        if numbers.notna().any():
            ax.xaxis.set_major_locator(MaxNLocator(4))
        else:
            ax.set_xticks([])
        ax.set_yticks(range(len(methods)), methods)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=11)
    if notes:
        text = "      ".join(f"{key}  {', '.join(sorted(reason))}" for key,reason in notes.items())
        fig.text(.52,.04, text+"      Hatching denotes unavailable measurements.", ha="center", fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["phase", "matrix", "resources"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--simulation", default="1")
    parser.add_argument("--scope", default="zt_resolved")
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    with style():
        if args.kind == "resources":
            fig = resources(df, args.simulation, args.scope)
        else:
            fig = {"phase": phase, "matrix": matrix}[args.kind](df)
        save(fig, args.output, args.input)
        plt.close(fig)


if __name__ == "__main__":
    main()
