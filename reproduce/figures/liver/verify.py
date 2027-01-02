"""Check the public liver plotting tables independently of model fitting."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

SOURCE = Path(__file__).resolve().parent / "source"
sys.path.insert(0, str(SOURCE.parents[2] / "liver/analysis"))
import klf10
import programs
from pathway_databases import bh, odds_ratio
from target_sets import CELL_TYPES, MODES, SPARSITIES, prepare_edges


def read(name):
    return pd.read_csv(SOURCE / (name + ".csv"), float_precision="round_trip")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def curves(edges):
    hours = np.arange(96) / 4
    phi = hours * np.pi / 12
    m, c, s = edges[["mesor", "cosine", "sine"]].to_numpy().T
    w = m[:, None] + c[:, None] * np.cos(phi) + s[:, None] * np.sin(phi)
    return w


def check_curves():
    density = read("phase_density")
    cohorts = density[["cell_type", "ZT_group", "n_cells"]].drop_duplicates()
    counts = cohorts.pivot(index="cell_type", columns="ZT_group", values="n_cells")
    check(set(counts.columns) == {"ZT02", "ZT06", "ZT10", "ZT14", "ZT18", "ZT22"} and
          counts.ge(31).all().all(), "Incomplete sampling ZT coverage")
    check(counts.sum(axis=1).to_dict() == {"Hep.PV": 11545, "Hep.CV": 4857, "Endothelial": 2015,
                                          "Fibroblasts": 964, "Kupffer cells": 955},
          "Nuclear counts differ from Figures 4, S8 and S9")
    features = read("programs")
    check(len(features) == 60 and features.groupby(["cell_type", "tf_subgroup"]).size().eq(6).all(),
          "Expected six TFs per mode and cell type")
    for prefix, count in [("", 60), ("core_", 30)]:
        data = read(prefix + "tf_curves")
        check(not data.duplicated(["cell_type", "tf", "phase_hour"]).any(), "Repeated TF phase")
        np.testing.assert_array_equal(np.sort(data.phase_hour), np.repeat(np.arange(96) / 4, count))
        np.testing.assert_allclose(np.log2(1 + data.target_count), data.activity_log2_target_count_plus_1)
        edges = read(prefix + "edges")
        np.testing.assert_array_equal(programs.extrema(edges).edge_subgroup, edges.edge_subgroup)
        if prefix:
            pv = data[data.cell_type == "Hep.PV"]
            check(set(pv.loc[pv.target_count > 0, "tf"]) == {"Nr1d1", "Nr1d2"}, "Core TF membership")
            check((edges.cell_type == "Hep.PV").sum() == 9, "Expected nine retained core edges")
        else:
            keys = ["cell_type", "tf", "target", "heatmap_row_order"]
            stored = read("selected_edge_curves").sort_values(keys + ["phase_hour"])
            model = edges.sort_values(keys)
            np.testing.assert_array_equal(model[keys].to_numpy().repeat(96, axis=0), stored[keys].to_numpy())
            w = curves(model)
            np.testing.assert_allclose(w.ravel(), stored.signed_weight, atol=1e-10)
            scaled = w / np.abs(w).max(axis=1, keepdims=True)
            np.testing.assert_allclose(scaled.ravel(), stored.row_scaled_signed_weight, atol=1e-10)
    atlas = read("atlas_targets")
    pv = atlas[atlas.present_PV].sort_values("display_row")
    np.testing.assert_array_equal(pv.display_row, np.arange(1, 833))
    first = curves(pv.head(1))[0]
    check(pv.target.iloc[0] == "Dusp16" and first[6 * 4] > 0 > first[10 * 4],
          "Expected a positive-to-negative change for Klf10 to Dusp16 in Figure 4H")
    np.testing.assert_allclose(programs.extrema(pv).peak_hour, pv.order_phase_h, atol=1e-10)
    np.testing.assert_allclose(np.abs(pv.mesor) + np.hypot(pv.cosine, pv.sine), pv.cycle_max_abs)
    net = read("layout_arrows").merge(read("network_edges"), on=["edge_index", "tf", "target"],
                                       how="left", validate="many_to_one")
    check(net.groupby("phase_hour").size().to_dict() == {6: 24, 18: 24}, "Snapshot rows")
    check(not net.duplicated(["phase_hour", "edge_index"]).any(), "Duplicate network row")
    np.testing.assert_array_equal(net.representative, net.representative_edge)
    phi = net.phase_hour * np.pi / 12
    np.testing.assert_allclose(net.signed_weight, net.mesor + net.cosine * np.cos(phi) + net.sine * np.sin(phi))
    snapshots = read("supplementary_networks")
    check(set(snapshots.phase_hour) == {0, 4, 12, 16} and
          snapshots.groupby(["cell_type", "tf", "target"]).phase_hour.nunique().eq(4).all(),
          "Supplementary snapshot identity")


def check_ora():
    queries = read("ora_queries")
    counts = read("ora_counts")
    check(len(queries) == 240 and len(counts) == 73270, "Expected 240 queries and 73,270 primary tests")
    families = queries[(queries.scope == "target") & (queries.sparsity == .01)]
    tests = counts.merge(families, on="family_id", how="left", validate="many_to_one")
    np.testing.assert_array_equal(tests.groupby("family_id").size(),
                                  families.sort_values("family_id").tested_term_count)
    k, n, K, N = tests.overlap, tests.query_scoreable_genes, tests.term_size, tests.background_scoreable
    check((K.between(10, 500) & (k >= 0) & (k <= K) & (k <= n) & (n >= 5)).all(), "Invalid term counts")
    tests["p_value"] = hypergeom.sf(k - 1, N, K, n)
    tests["odds_ratio"] = odds_ratio(k, n, K, N)
    tests["q_query"] = tests.groupby("family_id").p_value.transform(lambda x: bh(x.to_numpy()))
    keys = ["cell_type", "mode", "database", "term_id"]
    for name in ["ora_a", "ora_b", "ora_c"]:
        panel = read(name)
        if name == "ora_c":
            panel = pd.concat([panel.rename(columns={col + "_" + mode: col for col in
                               ["q_query", "overlap", "odds_ratio"]}).assign(mode=mode) for mode in MODES])
        joint = panel.merge(tests, on=keys, how="left", validate="one_to_one", suffixes=("", "_calc"))
        for col in ["p_value", "q_query", "odds_ratio", "overlap"]:
            if col in panel:
                np.testing.assert_allclose(joint[col], joint[col + "_calc"], rtol=1e-8, atol=0)
        eligible = (joint.q_query < .05) & (joint.odds_ratio > 1) & (joint.overlap >= 3)
        if name == "ora_a":
            check(eligible.all(), "Unreportable paired term")
        if name == "ora_b":
            np.testing.assert_array_equal(eligible, joint.significant)


def check_export(path):
    """Optional check against the original, separately obtained Q2 export."""
    exported = prepare_edges(path)
    selected, edges = programs.select(exported)
    for observed, name, keys in [(selected, "programs", ["cell_type", "tf"]),
                                  (edges, "edges", ["cell_type", "tf", "target"])]:
        expected = read(name)
        cols = expected.columns.intersection(observed.columns)
        pd.testing.assert_frame_equal(observed.sort_values(keys)[cols].reset_index(drop=True),
                                      expected.sort_values(keys)[cols].reset_index(drop=True),
                                      check_dtype=False, atol=1e-9, rtol=1e-9)
    queries = read("ora_queries")
    for density, column in SPARSITIES.items():
        by_group = exported[exported[column] > 0].groupby(["cell_type", "mode"])
        sub = queries[(queries.sparsity == density) & (queries.scope == "target")]
        for row in sub.itertuples():
            group = by_group.get_group((row.cell_type, row.mode))
            check(len(group) == row.retained_edge_count and group.target.nunique() == row.query_total_genes,
                  "ORA memberships differ from published counts")
    targets = exported[(exported.cell_type == "Hep.PV") & (exported.tf == "Klf10") &
                       (exported.retention_fraction_1pct > 0)]
    check(set(targets.target) == set(read("klf10_binding").target), "KLF10 retained targets differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, help="Optional Q2-ever coefficient table")
    args = parser.parse_args()
    check_curves()
    check_ora()
    klf10.check(SOURCE)
    if args.edges:
        check_export(args.edges)
    print("Liver source checks passed")
