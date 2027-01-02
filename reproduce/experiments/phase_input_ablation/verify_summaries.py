"""Cross-check the bundled Figure S7 table against external Scheme 2 summaries."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from plot import values
from prepare import HASHES, PROTOCOL, ROOT, verify


def check_tables(directory, data):
    keys = ["arm", "registered_scope", "sparsity"]
    for name, by_ct in [("phase_macro_fixed_density.csv", False), ("phase_fixed_density.csv", True)]:
        path = directory / name
        verify(path, HASHES["figure_sources"][name])
        index = keys + (["cell_type"] if by_ct else [])
        columns = PROTOCOL["ct_order"] if by_ct else ["macro"]
        table = pd.read_csv(path, float_precision="round_trip").set_index(index, verify_integrity=True)
        if len(table) != (72 if by_ct else 18):
            raise ValueError(f"Unexpected evaluation grid in {name}")
        for row in data.itertuples():
            arm = row.arm.lower().replace(" ", "_")
            key = (arm, row.scope, row.density)
            for column in columns:
                record = (*key, column) if by_ct else key
                if table.at[record, row.metric] != getattr(row, column):
                    raise ValueError(f"{record} {row.metric} differs from {name}")


def check(directory, tables=None):
    source = ROOT / "source_data.csv"
    verify(source, HASHES["figure_sources"][source.name])
    data = pd.read_csv(source, float_precision="round_trip")
    values(data)
    if tables is not None:
        check_tables(tables, data)
        print("Verified the original per-CT and macro tables")
    records = 0
    for (arm, scope, density), rows in data.groupby(["arm", "scope", "density"]):
        name = arm.lower().replace(" ", "_")
        policy = "global_rms" if scope == "Global" else "per_zt"
        prefix = "" if scope == "Global" else "macro_"
        for ct in PROTOCOL["ct_order"]:
            path = directory / ct / name / scope / str(density) / "summary.json"
            summary = json.loads(path.read_text(encoding="utf-8-sig"))
            if (summary["technical_status"] != "PASS" or summary["cell_type"] != ct
                    or summary["method_id"] != name or summary["method_kind"] != "continuous_fourier"
                    or summary["selection"]["policy"] != policy
                    or summary["selection"]["sparsity"] != density
                    or summary["topology"]["n_universe_edges"] != 381380
                    or summary["zt_hours"] != [0, 4, 8, 12, 16, 20]):
                raise ValueError(f"Unexpected evaluation identity in {path}")
            precision = summary["intersection"][prefix + "prediction_precision"]
            recall = summary["intersection"][prefix + "gt_recall"]
            denominator = .01 * precision + recall
            scores = dict(summary["weight_accuracy"], prediction_precision=precision, gt_recall=recall,
                          f0_1=1.01 * precision * recall / denominator if denominator else 0.)
            for metric, value in zip(rows.metric, rows[ct]):
                if not math.isclose(scores[metric], value, abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"{metric} disagrees with {path}")
            records += 1
    print(f"Verified {records} evaluations, {records * 6} CT values and {len(data)} bars")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tables", type=Path, help="Directory with the two original fixed-density CSVs")
    args = parser.parse_args()
    check(args.directory, args.tables)
