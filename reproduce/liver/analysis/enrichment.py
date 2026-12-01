"""Rebuild selected target/endpoint ORA from the frozen edge and pathway resources."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflows"))
from common import CONFIGS, dump, record, require_new_output, verify, verify_registry
import pathway_databases
import target_sets

def check(skeletons: Path, databases: Path, edges: Path) -> dict:
    skeleton_records = verify_registry(skeletons, CONFIGS / "skeleton_files.json")
    database_records = verify_registry(databases, CONFIGS / "pathway_database_files.json")
    expected = json.loads((CONFIGS / "downstream_files.json").read_text(encoding="utf-8"))
    edge_record = verify(edges, expected["q2_edges"])
    frame = target_sets.prepare_edges(edges)
    if frame.duplicated(["cell_type", "tf", "target"]).any():
        raise ValueError("Duplicated edge identity")
    if set(frame.cell_type) != set(target_sets.CELL_TYPES):
        raise ValueError("Selected five cell types are required")
    if not np.isfinite(frame[["abs_peak_zt_h", *target_sets.SPARSITIES.values()]].to_numpy()).all():
        raise ValueError("Non-finite edge statistics")
    if not frame.abs_peak_zt_h.between(0, 24, inclusive="left").all():
        raise ValueError("Peak phase must be in [0,24)")
    if not ((frame.retention_fraction_0p5pct >= 0) &
            (frame.retention_fraction_0p5pct <= frame.retention_fraction_1pct) &
            (frame.retention_fraction_1pct <= frame.retention_fraction_2pct) &
            (frame.retention_fraction_2pct <= 1)).all():
        raise ValueError("Top-density retention nesting differs")
    background, background_manifest = target_sets.load_backgrounds(skeletons)
    for ct, group in frame.groupby("cell_type"):
        if not set(group.target) <= background[ct]["target"] or not set(group.tf) <= background[ct]["endpoint"]:
            raise ValueError("Edge is outside the scoreable skeleton background")
    return {"status":"ORA_INPUT_CHECKS_PASS", "edge_rows":len(frame),
            "edge":edge_record, "skeletons":skeleton_records, "databases":database_records,
            "backgrounds":background_manifest.to_dict("records"), "model_executed":False}


def compare_membership(observed: pd.DataFrame, reference: Path) -> dict:
    expected = pd.read_csv(reference)
    keys = ["cell_type", "scope", "sparsity", "mode", "gene", "is_tf_endpoint", "is_target_endpoint"]
    a = observed[keys].sort_values(keys).reset_index(drop=True)
    b = expected[keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    return {"rows":len(a), "membership_exact":True}


def run(args) -> dict:
    require_new_output(args.output)
    checked = check(args.skeletons, args.databases, args.edges)
    databases, database_metadata = pathway_databases.load_databases(args.databases)
    backgrounds, background_manifest = target_sets.load_backgrounds(args.skeletons)
    edges = target_sets.prepare_edges(args.edges)
    # The full native function is retained. Its output includes every tested term,
    # zero-overlap tests, all prespecified queries and both alternative sparsities.
    ora, queries, coverage, membership = target_sets.run_ora(edges, backgrounds, databases, pathway_databases)
    comparisons = {}
    if args.reference:
        comparisons = compare_membership(membership, args.reference / "query_gene_membership.csv.gz")
        reference = pd.read_csv(args.reference / "ora_query_manifest.csv")
        keys = ["cell_type", "scope", "sparsity", "mode", "database"]
        pd.testing.assert_frame_equal(queries.sort_values(keys).reset_index(drop=True),
                                      reference.sort_values(keys).reset_index(drop=True), check_dtype=False)
        comparisons["query_manifest_equal"] = True
    args.output.mkdir(parents=True)
    for name, frame in (("ora_all_results.csv.gz",ora), ("ora_query_manifest.csv",queries),
                        ("database_coverage.csv",coverage), ("query_gene_membership.csv.gz",membership),
                        ("background_manifest.csv",background_manifest)):
        frame.to_csv(args.output / name, index=False)
    checked.update(status="ORA_COMPLETE_PENDING_VISUAL_REVIEW", test_rows=len(ora), queries=len(queries),
                   database_metadata=database_metadata, comparisons=comparisons,
                   outputs=[record(p) for p in args.output.iterdir()],
                   thresholds={"min_query":5,"term_size":[10,500],"min_overlap":3,"q":.05,"odds_ratio_above":1},
                   FDR="BH within cell type x scope x sparsity x mode x database",
                   primary_sparsity=.01, sensitivity_sparsities=[.005,.02],
                   mode_definition="8 <= abs_peak_zt_h < 20 is Light dominant; complement is Dark dominant",
                   interpretation="Operational inferred-phase windows; not a direct light-vs-dark significance test")
    dump(args.output / "analysis_manifest.json", checked)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("skeletons", "databases", "edges"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run and args.output is None:
        parser.error("--run requires --output")
    result = run(args) if args.run else check(args.skeletons,args.databases,args.edges)
    if args.report:
        dump(args.report,result)
    print(result["status"])


if __name__ == "__main__":
    main()
