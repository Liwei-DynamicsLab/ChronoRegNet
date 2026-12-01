"""Export the selected liver theta_hat readout with bounded-memory input batches."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import CONFIGS, dump, record, require_new_output, verify, verify_registry

CHECKPOINT = {"bytes": 57666344,
              "sha256": "1eb8f6223ead7bc500807e38fce7867401ccb5e04d6680fe81772f936bca4717"}


def check_inputs(input_dir: Path, snapshot: Path, checkpoint: Path) -> dict:
    import h5py
    import numpy as np
    import pandas as pd

    sources = verify_registry(snapshot, CONFIGS / "runtime_files.json")
    inputs = verify_registry(input_dir, CONFIGS / "input_files.json")
    inputs.append(verify(checkpoint, CHECKPOINT))
    meta = pd.read_csv(input_dir / "cell_metadata.csv", index_col=0)
    if len(meta) != 20753 or not meta.index.is_unique:
        raise ValueError("Selected cohort requires 20,753 unique cell IDs")
    if not (meta.condition_id == 0).all() or not meta.group.str.startswith("WT").all():
        raise ValueError("Expected constant WT condition, not sample ZT as model condition")
    if not np.array_equal(meta.global_idx, np.arange(len(meta))):
        raise ValueError("Cell row order differs")
    with h5py.File(input_dir / "adata_stage1_real_liver_wt_v1.h5ad", "r") as h5:
        for key in ("X_rna_scaled", "X_atac_scaled"):
            if h5[f"obsm/{key}"].shape != (20753, 2000):
                raise ValueError(f"Unexpected encoder matrix: {key}")
        ids = h5["obs"][h5["obs"].attrs["_index"]].asstr()[:].tolist()
        if ids != meta.index.astype(str).tolist():
            raise ValueError("Metadata and H5AD cell axes differ")
    return {"status": "INPUT_AND_RUNTIME_CHECKS_PASS", "inputs": inputs, "runtime": sources,
            "cells": 20753, "genes": 2000, "batch_size": 128, "readout": "theta_hat",
            "sample_ZT_is_model_input": False, "model_executed": False}


def run(input_dir: Path, snapshot: Path, checkpoint: Path, output: Path,
        reference: Path | None = None, limit: int | None = None) -> dict:
    import torch
    import h5py
    import numpy as np
    import pandas as pd
    from target_adapter import load_frozen_training

    require_new_output(output)
    manifest = check_inputs(input_dir, snapshot, checkpoint)
    # Trusted pickle loading is permitted only after the exact checkpoint hash check.
    training = load_frozen_training(snapshot)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(checkpoint_data["epoch"]) != 133 or checkpoint_data["train_cfg"].lambda_reg != 0.1:
        raise ValueError("Checkpoint selection differs from the selected fit")
    model = training.ClockVAE.from_train_config(
        model_cfg=checkpoint_data["model_cfg"], train_cfg=checkpoint_data["train_cfg"],
        n_conditions=int(checkpoint_data.get("n_conditions", 1)))
    model.load_state_dict(checkpoint_data["model_state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(2)
    meta = pd.read_csv(input_dir / "cell_metadata.csv", index_col=0)
    count = len(meta) if limit is None else min(limit, len(meta))
    if count < 1:
        raise ValueError("Sample limit must be positive")
    meta = meta.iloc[:count].copy()
    values = {name: [] for name in ("theta_hat", "kappa", "mu_joint")}
    with h5py.File(input_dir / "adata_stage1_real_liver_wt_v1.h5ad", "r") as h5, torch.no_grad():
        for start in range(0, count, 128):
            stop = min(start + 128, count)
            rows = meta.iloc[start:stop]
            result = model.predict_full(
                torch.from_numpy(np.asarray(h5["obsm/X_rna_scaled"][start:stop], dtype=np.float32)),
                torch.from_numpy(np.asarray(h5["obsm/X_atac_scaled"][start:stop], dtype=np.float32)),
                torch.from_numpy(rows.ct_label.to_numpy(dtype=np.int64)),
                torch.from_numpy(rows.condition_id.to_numpy(dtype=np.int64)))
            for key in values:
                values[key].append(result[key].cpu().numpy().reshape(-1))
    values = {key: np.concatenate(parts).astype(np.float32) for key, parts in values.items()}
    if not all(np.isfinite(v).all() for v in values.values()) or (values["kappa"] < 0).any():
        raise ValueError("Non-finite prediction or negative concentration")
    # This wrapping follows the selected export rather than a posterior-mean readout.
    phase = np.mod(values["theta_hat"], 2 * np.pi).astype(np.float32)
    meta["pred_phase_rad"] = phase
    meta["pred_phase_h"] = phase / (2 * np.pi) * 24
    meta["kappa"] = values["kappa"]
    meta["mu_joint"] = values["mu_joint"]
    comparison = {}
    if reference is not None:
        expected_ids = np.load(reference / "cell_ids.npy", allow_pickle=False)[:count].astype(str)
        if not np.array_equal(expected_ids, meta.index.astype(str).to_numpy()):
            raise ValueError("Reference cell identity differs")
        for name, observed in (("stage1_phases.npy", phase), ("stage1_kappa.npy", values["kappa"]),
                               ("stage1_mu_joint.npy", values["mu_joint"])):
            expected = np.load(reference / name, allow_pickle=False)[:count]
            delta = np.abs(observed.astype(float) - expected.astype(float))
            if "phases" in name or "mu_joint" in name:
                delta = np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
            comparison[name] = {"max_absolute_difference": float(delta.max()),
                                "absolute_tolerance": 1e-4,
                                "within_cpu_float32_tolerance": bool(np.all(delta <= 1e-4))}
        if not all(x["within_cpu_float32_tolerance"] for x in comparison.values()):
            raise ValueError(f"CPU inference differs from the selected export: {comparison}")
    output.mkdir(parents=True)
    for name, data in (("stage1_phases.npy", phase), ("stage1_kappa.npy", values["kappa"]),
                       ("stage1_mu_joint.npy", values["mu_joint"]),
                       ("cell_ids.npy", meta.index.to_numpy(dtype=str))):
        np.save(output / name, data)
    meta.to_csv(output / "cell_phase_predictions.csv", index_label="cell_id")
    manifest.update(status="INFERENCE_COMPLETE_PENDING_VISUAL_REVIEW", model_executed=True,
                    cells=count, full_cohort=count == 20753, execution="cpu", no_training=True,
                    comparison=comparison, outputs=[record(p) for p in output.iterdir()])
    dump(output / "inference_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "snapshot-root", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--limit", type=int, help="Diagnostic prefix only; never accepted as the full cohort")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        if args.output is None:
            parser.error("--run requires --output")
        result = run(args.input, args.snapshot_root, args.checkpoint, args.output, args.reference, args.limit)
    else:
        result = check_inputs(args.input, args.snapshot_root, args.checkpoint)
    print(result["status"])


if __name__ == "__main__":
    main()
