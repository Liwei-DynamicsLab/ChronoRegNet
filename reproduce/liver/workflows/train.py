"""Fit the manuscript-selected liver model using its verified frozen runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

import target_adapter as adapter

EXPECTED = dict(lambda_rna=1.0, lambda_atac=0.4, lambda_kl=0.1, lambda_reg=0.1,
                lambda_anch=0.1, kappa_zt=0.0, lambda_cons=0.15, lambda_unif=0.0001,
                lambda_clock=0.0, kl_free_bits=0.3, kl_warmup_epochs=30,
                kl_warmup_type="cosine", max_epochs=150, patience=12, eval_every=2,
                batch_size=128, lr=1e-4, weight_decay=0.0, modality_dropout=0.1,
                num_workers=0, use_rna=True, use_atac=True, use_poe=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    snapshot = args.snapshot_root.resolve(strict=True)
    source = args.input.resolve(strict=True)
    output = args.output.resolve()
    require(not output.exists(), "Refusing to overwrite an existing run directory")
    require(not any(name.startswith("ABLATION_") for name in os.environ),
            "Inherited ablation overrides are forbidden")
    input_index = Path(__file__).parents[1] / "configs/input_files.json"
    for item in json.loads(input_index.read_text(encoding="utf-8")):
        path = (source / item["path"]).resolve()
        require(path.is_relative_to(source), "Input path escapes input root")
        require(path.is_file() and path.stat().st_size == item["bytes"], "Input file differs: " + item["path"])
        require(adapter.sha256_file(path) == item["sha256"], "Input hash differs: " + item["path"])
    acceptance = json.loads((source / "input_acceptance.json").read_text(encoding="utf-8"))
    require(acceptance["status"] == "INPUT_PREPARATION_COMPLETE"
            and acceptance["data_checks"] == acceptance["visual_checks"] == "PASS", "Input acceptance is incomplete")
    visual = json.loads((source / "visualization/visual_qa_report.json").read_text(encoding="utf-8"))
    require(visual["automated_status"] == visual["manual_review_status"] == "PASS", "Input visual review is incomplete")
    index = Path(__file__).parents[1] / "configs/runtime_files.json"
    for item in json.loads(index.read_text(encoding="utf-8")):
        path = (snapshot / item["path"]).resolve()
        require(path.is_relative_to(snapshot), "Runtime path escapes snapshot")
        require(path.is_file() and path.stat().st_size == item["bytes"], "Runtime file missing or changed: " + item["path"])
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], "Runtime source hash differs: " + item["path"])
    training = adapter.load_frozen_training(snapshot)
    from src.stage1.seed_selection import apply_seed_contract, validate_seed_training_split

    original_model_config = training.get_model_config
    original_train_config = training.get_train_config
    original_loader = training.load_real_data
    contract = json.loads((source / "seed_selection.json").read_text(encoding="utf-8"))
    with np.load(source / "training_only_scalers.npz", allow_pickle=False) as archive:
        scalers = {key: archive[key].copy() for key in archive.files}

    def model_config(*values, **kwargs):
        config = original_model_config(*values, **kwargs)
        apply_seed_contract(config, source)
        require(config.n_marker == 99 and config.n_hvg == 1901 and config.rna_dim == config.ga_dim == 2000,
                "Selected 99-seed/1901-background feature contract differs")
        return config

    def train_config(*values, **kwargs):
        config = original_train_config(*values, **kwargs)
        for key, expected in EXPECTED.items():
            require(getattr(config, key) == expected, "Frozen training setting differs: " + key)
        return config

    def load_aligned(*values, **kwargs):
        dataset = original_loader(*values, **kwargs)
        require(len(dataset) == 20753, "Unexpected selected training cohort")
        indices = np.flatnonzero(dataset.cell_meta["split"].to_numpy() == "train")
        validate_seed_training_split(contract, indices, len(dataset))
        for name in ("seed_selection.json", "n_marker.npy"):
            shutil.copy2(source / name, output / name)
        return adapter.TargetAlignedDataset(dataset, scalers)

    training.get_model_config = model_config
    training.get_train_config = train_config
    training.load_real_data = load_aligned
    training.train_epoch = lambda *values, **kwargs: adapter.aligned_train_epoch(training, *values, **kwargs)
    training.validate = lambda *values, **kwargs: adapter.aligned_validate(training, *values, **kwargs)
    model_config("mouse")
    train_config("mouse")
    if not args.run:
        print("INPUT_RUNTIME_AND_CONFIG_PASS: fitting has not started")
        return
    values = argparse.Namespace(data_mode="real", data_dir=str(source),
        real_h5ad=str(source / "adata_stage1_real_liver_wt_v1.h5ad"),
        run_dir=str(output), species="mouse", seed=42, resume=False,
        reconstruction_target_contract=adapter.TARGET_CONTRACT,
        frozen_training_sha256=adapter.EXPECTED_TRAIN_SHA256)
    training.train(values)


if __name__ == "__main__":
    main()
