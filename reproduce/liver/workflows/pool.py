"""Check or execute the selected within-cell-type, within-condition K=30 pooling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import CONFIGS, dump, record, require_new_output, verify_registry


def check(inference: Path, metadata: Path, reference: Path | None = None) -> dict:
    import numpy as np
    import pandas as pd
    from chronoregnet import pooling

    verify_registry(inference, CONFIGS / "inference_files.json")
    phase, kappa = pooling.load_stage1_latent(inference)
    ids = np.load(inference / "cell_ids.npy", allow_pickle=False).astype(str)
    frame = pd.read_csv(metadata, index_col=0)
    if len(frame) != 20753 or not frame.index.is_unique or not np.array_equal(ids, frame.index.astype(str)):
        raise ValueError("Inference and selected cohort identity/order differ")
    groups = (frame.celltype.astype(str) + "\x1fWT").to_numpy()
    if not frame.group.str.startswith("WT").all() or not (frame.condition_id == 0).all():
        raise ValueError("The selected pooling cohort is WT only")
    neighbors, distance = pooling.build_within_group_circular_knn(phase, groups, 30)
    pooled_phase, pooled_kappa = pooling.uncertainty_weighted_pool_phase(phase, kappa, neighbors)
    comparisons = {}
    if reference:
        for name, values in (("knn_neighbor_idx_sum.npy", neighbors), ("knn_neighbor_dist_sum.npy", distance),
                             ("stage1_phases_pooled.npy", pooled_phase), ("stage1_kappa_pooled.npy", pooled_kappa)):
            expected = np.load(reference / name, allow_pickle=False)
            comparisons[name] = {"exact_array_match": bool(np.array_equal(values, expected)),
                                 "max_absolute_difference": float(np.max(np.abs(values.astype(float)-expected.astype(float))))}
        if not all(item["exact_array_match"] for item in comparisons.values()):
            raise ValueError(f"The installed pooling implementation differs from selected outputs: {comparisons}")
    return {"status": "POOLING_NUMERIC_CHECKS_PASS", "cells": len(frame), "k": 30, "pool_size": 31,
            "rna_sum_executed": False, "comparisons": comparisons,
            "inputs": [record(inference / n) for n in ("stage1_phases.npy", "stage1_kappa.npy", "cell_ids.npy")]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    result = check(args.inference, args.input / "cell_metadata.csv", args.reference)
    if args.run:
        from chronoregnet import pooling
        if args.output is None:
            parser.error("--run requires --output")
        require_new_output(args.output)
        pooling.main(["--stage1_dir", str(args.inference), "--rna_h5ad",
                      str(args.input / "adata_stage1_real_liver_wt_v1.h5ad"),
                      "--output_dir", str(args.output), "--k", "30", "--celltype_key", "celltype",
                      "--condition_key", "condition", "--dense_row_chunk_size", "256"])
        result.update(status="POOLING_COMPLETE_PENDING_VISUAL_REVIEW", rna_sum_executed=True)
        dump(args.output / "reproduction_check.json", result)
    if args.report:
        dump(args.report, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
