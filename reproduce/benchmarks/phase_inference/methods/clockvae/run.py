"""fit the default ClockVAE on one threshold-selected scale panel."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch

from reproduce.benchmarks.phase_inference.common import COHORTS, read_json, record, verify_record, write_json, now


def configure(root, cohort):
    if any(key.startswith("ABLATION_") for key in os.environ):
        raise RuntimeError("Remove inherited ablation overrides before running this campaign")
    directory = root / "data" / cohort
    manifest = read_json(directory / "input_manifest.json")
    for name, item in manifest["training_files"].items():
        verify_record(directory / "clockvae_input" / name, item)
    from chronoregnet.clockvae import config, train
    count = manifest["seed_count"]
    config.SPECIES_CONFIG["mouse"] = {**config.SPECIES_CONFIG["mouse"],
        "n_marker": count, "n_hvg": 2000-count, "anchor_genes": [], "peak_hours": {}}
    original_loader, original_config = train.load_synthetic_data_full, train.get_train_config

    def loader(path):
        dataset = original_loader(path)
        dataset.theta_true.fill_(-1)
        return dataset

    def get_config(species):
        cfg = original_config(species)
        for key, value in read_json(root / "protocol.json")["loss_contract"].items():
            if getattr(cfg, key) != value:
                raise ValueError(f"The frozen default differs: {key}")
        cfg.preset_val_idx = str(directory / "val_idx.npy")
        return cfg

    train.load_synthetic_data_full, train.get_train_config = loader, get_config
    torch.set_num_threads(2)
    return directory, manifest, train


def smoke(root, cohort):
    directory, manifest, train = configure(root, cohort)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    dataset = train.load_synthetic_data_full(str(directory / "clockvae_input"))
    names = (directory / "seed_genes.txt").read_text().splitlines()
    train.validate_anchor_nonzero(dataset, manifest["seed_count"], names, n_sample=len(dataset))
    train_idx, val_idx = train.split_by_celltype(dataset, val_ratio=0.5, seed=42)
    if not np.array_equal(train_idx, np.load(directory / "train_idx.npy")) or not np.array_equal(val_idx, np.load(directory / "val_idx.npy")):
        raise ValueError("The prepared split differs from the native training split")
    train.set_seed(42)
    cfg = train.get_train_config("mouse")
    model = train.ClockVAE.from_train_config(train.get_model_config("mouse"), cfg, n_conditions=1).cuda()
    indices = train_idx[:min(32, len(train_idx))]
    batch = {name: torch.stack([dataset[int(index)][name] for index in indices]).cuda() for name in dataset[0]}
    model.eval()
    with torch.no_grad():
        loss, terms = model.compute_loss(batch, cfg, epoch=31)
        inference = model.predict_full(batch["x_rna"], batch["x_atac"],
                                       batch["cell_type_id"].long(), batch["condition_id"].long())
    if not torch.isfinite(loss) or not torch.all(dataset.theta_true == -1):
        raise ValueError("Forward loss or truth masking failed")
    if not torch.isfinite(inference["theta_hat"]).all() or not torch.isfinite(inference["kappa"]).all():
        raise ValueError("The inference export preflight failed")
    receipt = {"status": "PASS", "cohort": cohort, "seed_count": len(names),
               "loss": float(loss.cpu()), "cuda": torch.cuda.get_device_name(),
               "training_cells": len(train_idx), "validation_cells": len(val_idx),
               "optimization_started": False, "true_phase_hidden": True,
               "input_manifest": record(directory / "input_manifest.json")}
    write_json(root / "preflight" / f"clockvae_{cohort}.json", receipt)
    print(receipt)


def fit(root, cohort):
    directory, manifest, train = configure(root, cohort)
    gate = read_json(root / "preflight" / f"clockvae_{cohort}.json")
    if gate["status"] != "PASS" or gate["input_manifest"]["sha256"] != record(directory / "input_manifest.json")["sha256"]:
        raise ValueError("ClockVAE preflight is absent or stale")
    if read_json(root / "visualization/visual_qa_report.json")["manual_visual"] != "PASS":
        raise ValueError("Input visualization has not been reviewed")
    output = root / "results/clockvae" / cohort
    if output.exists():
        raise FileExistsError(output)
    argv = sys.argv
    try:
        sys.argv = ["clockvae", "--data_dir", str(directory / "clockvae_input"),
                    "--run_dir", str(output / "training"), "--species", "mouse", "--seed", "42"]
        args = train.parse_args()
    finally:
        sys.argv = argv
    train.train(args)
    checkpoint = output / "training/checkpoints/best_model.pt"
    from chronoregnet.clockvae.inference.latent import load_model
    model, _, device = load_model(str(checkpoint))
    with np.load(directory / "method_input.npz", allow_pickle=False) as archive:
        rows = archive["row_id"].copy()
        rna, atac, ct, condition = [archive[name].copy() for name in ("x_rna", "x_atac", "cell_type_id", "condition_id")]
    prediction, uncertainty = [], []
    with torch.no_grad():
        for first in range(0, len(rows), 256):
            last = min(first+256, len(rows))
            tensors = [torch.as_tensor(rna[first:last], dtype=torch.float32, device=device),
                       torch.as_tensor(atac[first:last], dtype=torch.float32, device=device),
                       torch.as_tensor(ct[first:last], dtype=torch.long, device=device),
                       torch.as_tensor(condition[first:last], dtype=torch.long, device=device)]
            result = model.predict_full(*tensors)
            prediction.extend(result["theta_hat"].cpu().numpy().reshape(-1))
            uncertainty.extend(result["kappa"].cpu().numpy().reshape(-1))
    if not np.isfinite(prediction).all() or not np.isfinite(uncertainty).all():
        raise ValueError("Non-finite model predictions")
    pd.DataFrame({"row_id": rows, "theta_pred": np.asarray(prediction) % (2*np.pi),
                  "posterior_kappa": uncertainty}).to_csv(output / "predictions.csv", index=False)
    selected = read_json(output / "training/metrics.json")
    history = pd.read_csv(output / "training/training_history.csv")
    eligible = history.loc[history.selection_eligible.astype(bool)]
    if (selected["theta_true_used_for_selection"] or selected["best_epoch"] < 31 or not len(eligible)
            or not np.isfinite(history.trn_loss).all() or not np.isfinite(eligible.val_loss).all()):
        raise ValueError("The checkpoint-selection acceptance failed")
    write_json(output / "method_manifest.json", {"technical_status": "PASS",
        "scientific_status": "FIT_COMPLETE_PENDING_EVALUATION", "method": "ClockVAE",
        "finished_at": now(), "cohort": cohort, "seed_count": manifest["seed_count"],
        "true_phase_used_for_fit_or_selection": False, "sample_zt_used_for_training": True,
        "selection_metric": selected["selection_metric"], "checkpoint": record(checkpoint),
        "predictions": record(output / "predictions.csv"), "input_manifest": record(directory / "input_manifest.json"),
        "authority_replaced": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "fit"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    args = parser.parse_args()
    (smoke if args.mode == "smoke" else fit)(args.root, args.cohort)
