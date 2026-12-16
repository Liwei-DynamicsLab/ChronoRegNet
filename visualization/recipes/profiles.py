"""Plot precomputed scores or measured errors. No model fitting or rescoring."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import METHODS, ordered, P, save, style

C = P["palette"]
COLORS = [C[f"C{i}"] for i in (1, 4, 5, 2, 3, 8, 6, 7)]
LABEL = {"prediction_precision": "Precision", "gt_recall": "Recall",
         "f0_1": r"$F_{0.1}$", "mean_edge_mae": "MAE", "mean_edge_medae": "MedAE",
         "mean_edge_rmse": "RMSE"}
MARKERS = "os^Dvp<>"
DENSITIES = {"0p5pct": .005, "1pct": .01, "2pct": .02}


def check(frame):
    if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Provide a complete finite table for each panel. Do not fill missing values with zero.")
    if len(frame.columns) > len(COLORS):
        raise ValueError("Use at most eight series per view.")


def legend(fig, axis):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1.07),
               ncol=min(len(labels), 4), columnspacing=1.4)


def benchmarks(df, radar):
    if "registered_scope" in df and df.registered_scope.nunique() > 1:
        raise ValueError("Use a single evaluation scope per CSV.")
    df = df.copy()
    df["density"] = [DENSITIES[s] if s in DENSITIES else float(s) for s in df.density]
    if not df.density.between(0, 1, inclusive="right").all():
        raise ValueError("Supply a positive selection fraction in (0,1].")
    names = ordered(df.public_method)
    colors = [C["C"+str(METHODS.index(m)+1)] if m in METHODS else COLORS[i % 8]
              for i, m in enumerate(names)]
    keys = [key for key in LABEL if key in set(df.metric)]
    fractions = np.sort(df.density.unique())
    if not keys or not len(fractions) or (radar and len(keys) < 3):
        raise ValueError("Use recognized benchmark metrics. Radar charts need at least three.")
    n = len(fractions) if radar else len(keys)
    fig, axs = plt.subplots(1, n, figsize=((3.55 if radar else 2.65)*n, 3.15),
                            squeeze=False, subplot_kw={"polar": True} if radar else {})
    for a, key in zip(axs[0], fractions if radar else keys):
        if radar:
            t = df[(df.density == key) & df.metric.isin(keys)]
            table = t.pivot(index="metric", columns="public_method",
                            values="display_normalized_performance").reindex(index=keys, columns=names)
            check(table)
            if not np.all((0 <= table.values) & (table.values <= 1)):
                raise ValueError("Expected normalized performance in [0,1], higher is better.")
            angle = np.linspace(0, 2*np.pi, len(keys), endpoint=False)
            a.set_theta_offset(np.pi/2)
            a.set_theta_direction(-1)
            a.set_xticks(angle, [LABEL[k] for k in keys], size=8.5)
            a.set_ylim(0, 1)
            a.set_yticks([.5, 1], ["0.5", "1"], size=8)
            a.set_title(f"Top {100*key:g}%", pad=18)
            a.grid(color="#CDD5DC", linewidth=.65)
            for j,name in enumerate(names):
                v = table[name].to_numpy()
                a.plot(np.r_[angle, angle[0]], np.r_[v, v[0]], lw=1.05, color=colors[j],
                       label=name, marker=MARKERS[j], ms=3, markeredgewidth=.4, markeredgecolor="white")
        else:
            table = df[df.metric == key].pivot(index="density", columns="public_method",
                                                values="raw_value").reindex(index=fractions, columns=names)
            check(table)
            factor = 100 if key in ("prediction_precision", "gt_recall", "f0_1") else 1
            for j,name in enumerate(names):
                a.plot(100*fractions, factor*table[name], lw=1.2, color=colors[j],
                       label=name, marker=MARKERS[j], ms=4)
            a.set_xticks(100*fractions, [f"{100*d:g}%" for d in fractions])
            a.set_title(LABEL[key] + (" (%)" if factor == 100 else ""))
            a.set_xlabel("Edge density")
            a.spines[["top", "right"]].set_visible(False)
            a.grid(axis="y", color="#E0E5E8", lw=.65)
    fig.subplots_adjust(wspace=.52, top=.66 if radar else .72, bottom=.19)
    legend(fig, axs[0,0])
    return fig


def dispersion(df):
    labels = {"direct_sample_zt":"Direct ZT", "zt_only":"Background features + ZT",
              "original_27":"27 seed genes + ZT", "selected_78":"78 seed genes + ZT"}
    order = [v for v in labels if v in set(df.arm)] + [v for v in df.arm.unique() if v not in labels]
    table = df.pivot(index="kappa_bio", columns="arm", values="mae_h").sort_index()[order]
    check(table)
    if (table.values < 0).any() or (table.values > 12).any() or (table.index < 0).any():
        raise ValueError("Use nonnegative concentration and 24 h circular MAE between 0 and 12 h.")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for j, name in enumerate(order):
        ax.plot(table.index, table[name], marker=MARKERS[j], ms=5, lw=1.45,
                color=COLORS[j], label=labels.get(name, name))
    ax.set(xlabel=r"Phase concentration ($\kappa_{\mathrm{bio}}$)", ylabel="Circular MAE (h)")
    if len(table.index) <= 12:
        ax.set_xticks(table.index,[f"{v:g}" for v in table.index])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#E0E5E8", lw=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=["radar","sensitivity","dispersion"])
    cli.add_argument("input")
    cli.add_argument("output")
    args = cli.parse_args()
    frame = pd.read_csv(args.input)
    with style():
        view = dispersion(frame) if args.kind=="dispersion" else benchmarks(frame, args.kind=="radar")
        save(view, args.output, args.input)
