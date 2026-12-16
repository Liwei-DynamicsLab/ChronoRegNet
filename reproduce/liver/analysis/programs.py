"""Recover TF programs and representative edges from the retained liver coefficients."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from target_sets import MODES, peak_modes


def extrema(edges):
    """Classify the larger absolute extremum of a first harmonic, favoring its maximum on ties."""
    out = edges.copy()
    m, c, s = out[["mesor", "cosine", "sine"]].to_numpy(dtype=float).T
    if not np.isfinite([m, c, s]).all():
        raise ValueError("Non-finite harmonic coefficient")
    amplitude = np.hypot(c, s)
    phi = np.arctan2(s, c) % (2 * np.pi)
    upper, lower = m + amplitude, m - amplitude
    choose_upper = np.abs(upper) >= np.abs(lower)
    peak = np.where(choose_upper, phi, phi + np.pi) % (2 * np.pi)
    out["peak_hour"] = (peak * 24 / (2 * np.pi)) % 24
    out["edge_subgroup"] = peak_modes(out.peak_hour)
    out["absolute_peak_weight"] = np.abs(np.where(choose_upper, upper, lower))
    out["cycle_rms"] = np.sqrt(m**2 + (c**2 + s**2) / 2)
    out["nonpositive"] = upper <= 0
    out["row_phase"] = ((phi + np.pi * (upper <= 0)) * 24 / (2 * np.pi)) % 24
    return out


def summarize(edges):
    """Use each TF's 1%-ever outgoing edges once, with RMS weights."""
    light = edges.edge_subgroup.eq(MODES[0])
    angle = edges.peak_hour * (2 * np.pi / 24)
    weights = edges.cycle_rms
    df = edges.assign(
        light=weights.where(light, 0), dark=weights.where(~light, 0),
        lx=(weights * np.cos(angle)).where(light, 0), ly=(weights * np.sin(angle)).where(light, 0),
        dx=(weights * np.cos(angle)).where(~light, 0), dy=(weights * np.sin(angle)).where(~light, 0),
    )
    group = df.groupby(["cell_type", "tf"])
    out = group[["light", "dark", "lx", "ly", "dx", "dy"]].sum()
    out["q1_ever_retained_edge_count"] = group.size()
    out["max_absolute_peak_weight"] = group.absolute_peak_weight.max()
    out["program_total_strength"] = total = out.light + out.dark
    out["program_contrast"] = (out.light - out.dark) / total.replace(0, np.nan)
    out["dominant_program_strength"] = out[["light", "dark"]].max(axis=1)
    pick = out.light >= out.dark
    out["tf_subgroup"] = np.where(pick, MODES[0], MODES[1])
    x, y = np.where(pick, out.lx, out.dx), np.where(pick, out.ly, out.dy)
    out["dominant_peak_phase_h"] = np.where(total > 0, np.arctan2(y, x) * 12 / np.pi % 24, np.nan)
    out["program_strength_percentile"] = total.groupby(level="cell_type").rank(pct=True)
    return out.drop(columns=["lx", "ly", "dx", "dy"]).rename(columns={
        "light": "light_program_strength", "dark": "dark_program_strength"
    }).reset_index()


def select(edges):
    """Select six TFs per mode, then 30 edges per cell type in manuscript order."""
    if edges[["cell_type", "tf", "target"]].isna().any().any() or edges.duplicated(
            ["cell_type", "tf", "target"]).any():
        raise ValueError("Missing or duplicated edge identity")
    retained = extrema(edges.loc[edges.retention_fraction_1pct > 0])
    summary = summarize(retained)
    ranked = summary.sort_values(
        ["program_total_strength", "dominant_program_strength", "max_absolute_peak_weight",
         "q1_ever_retained_edge_count", "tf"], ascending=[False, False, False, False, True])
    groups = ["cell_type", "tf_subgroup"]
    ranked["display_rank_within_subgroup"] = ranked.groupby(groups).cumcount() + 1
    selected = ranked[ranked.display_rank_within_subgroup <= 6]
    if not selected.groupby("cell_type").size().reindex(edges.cell_type.unique()).eq(12).all():
        raise ValueError("Need six eligible TFs in each program per cell type")
    pool = retained.merge(selected[["cell_type", "tf"]], validate="many_to_one").sort_values(
        ["absolute_peak_weight", "retention_fraction_1pct", "cycle_rms", "tf", "target"],
        ascending=[False, False, False, True, True])
    first = ~pool.duplicated(["cell_type", "tf"])
    display = pd.concat([pool[first], pool[~first]]).groupby("cell_type").head(30).copy()
    if not display.groupby("cell_type").size().eq(30).all():
        raise ValueError("Insufficient edges for the representative heatmap")
    display = display.sort_values(["cell_type", "nonpositive", "row_phase", "absolute_peak_weight",
                                   "tf", "target"], ascending=[True, True, True, False, True, True])
    display["heatmap_row_order"] = display.groupby("cell_type").cumcount() + 1
    return selected, display


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    programs, edges = select(pd.read_csv(args.edges))
    args.output.mkdir(parents=True, exist_ok=False)
    programs.to_csv(args.output / "programs.csv", index=False)
    edges.to_csv(args.output / "edges.csv", index=False)
