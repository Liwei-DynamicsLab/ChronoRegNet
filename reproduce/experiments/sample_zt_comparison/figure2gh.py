"""Rebuild the four-concentration view of the phase dispersion scan."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCES = ROOT.parents[1] / "figures/source_data/sample_zt_comparison"
CONCENTRATIONS = {"kappa_02": 0.2, "kappa_08": 0.8, "kappa_16": 1.6, "kappa_20": 2.0}
SERIES = {
    "selected_78": ("ClockVAE (Seed + ZT)", "C1", "o", "-"),
    "zt_only": ("ClockVAE (ZT only)", "C3", "^", "-"),
    "direct_sample_zt": ("Sample ZT (no model)", "gray_dark", "s", "--"),
}


def select_panels(scan):
    rows = scan[scan.key.isin(CONCENTRATIONS) & scan.arm.isin(SERIES)].copy()
    expected = {(key, arm) for key in CONCENTRATIONS for arm in SERIES}
    if len(rows) != len(expected) or set(zip(rows.key, rows.arm)) != expected:
        raise ValueError("Expected three distinct arms at each of four concentrations")
    if not (rows.key.map(CONCENTRATIONS) == rows.kappa_bio).all():
        raise ValueError("Inconsistent concentration labels")
    if not rows.mae_h.between(0, 12).all():
        raise ValueError("Invalid circular MAE")
    direct = rows.arm == "direct_sample_zt"
    if not (rows.loc[~direct, "initialization_seed"] == 42).all():
        raise ValueError("Unexpected model initialization")
    rows["initialization_seed"] = rows.initialization_seed.astype("Int64")
    rows.loc[direct, "initialization_seed"] = pd.NA
    reference = rows[rows.arm == "zt_only"].set_index("key").mae_h
    rows["delta_mae_h"] = rows.mae_h - rows.key.map(reference)
    if not np.allclose(rows.delta_mae_h, rows.delta_vs_clockvae_zt_h, atol=1e-12, rtol=0):
        raise ValueError("Differences must use the background ClockVAE reference")
    return rows[["key", "kappa_bio", "arm", "initialization_seed", "mae_h", "delta_mae_h"]].sort_values(
        ["key", "arm"], ignore_index=True
    )


def manuscript_table():
    computed = select_panels(pd.read_csv(SOURCES / "metrics.csv"))
    source = pd.read_csv(SOURCES / "figure2gh.csv", dtype={"initialization_seed": "Int64"})
    source = source.sort_values(["key", "arm"], ignore_index=True)
    pd.testing.assert_frame_equal(computed, source, rtol=0, atol=1e-12)
    return source


def draw(table, output):
    import matplotlib.pyplot as plt

    palette = json.loads((ROOT / "palette.json").read_text(encoding="utf-8"))["palette"]
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "figure2gh.csv", index=False)
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "svg.fonttype": "none", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, (g, h) = plt.subplots(1, 2, figsize=(7.6, 3.5))
        fig.subplots_adjust(left=0.085, right=0.975, bottom=0.28, top=0.87, wspace=0.35)
        h.axhline(0, color=palette["gray_dark"], lw=0.9, ls=":")
        for arm, (label, color, marker, style) in SERIES.items():
            arm_data = table[table.arm == arm].sort_values("kappa_bio")
            line = dict(color=palette[color], marker=marker, ls=style, lw=1.2, markersize=4)
            g.plot(arm_data.kappa_bio, arm_data.mae_h, label=label, **line)
            if arm != "zt_only":
                h.plot(arm_data.kappa_bio, arm_data.delta_mae_h, **line)
        for axis, letter, title in ((g, "g", "Phase recovery"), (h, "h", "Relative MAE")):
            axis.set_xticks(list(CONCENTRATIONS.values()))
            axis.set_xlabel(r"Biological concentration ($\kappa_{\mathrm{bio}}$)")
            axis.set_title(title, fontsize=10, weight="bold")
            axis.text(-0.15, 1.04, letter, transform=axis.transAxes, fontsize=12, weight="bold")
        g.set(ylabel="Circular MAE (h)", ylim=(0, 6.2))
        h.set(ylabel="ΔMAE vs ClockVAE (ZT only) (h)", ylim=(-1.45, 1.45),
              yticks=[-1.4, -0.7, 0, 0.7, 1.4])
        fig.legend(loc="lower center", ncol=3, fontsize=8.5, frameon=False)
        for extension in ("png", "svg", "pdf"):
            fig.savefig(output / f"figure2gh.{extension}", dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write standalone panels and their source table")
    args = parser.parse_args()
    data = manuscript_table()
    print("Verified 12 MAEs and 8 contrasts against the scan.")
    if args.output:
        draw(data, args.output)
