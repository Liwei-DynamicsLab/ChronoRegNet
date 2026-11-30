"""Run the real-liver Stage1 target-alignment sensitivity experiment.

The frozen 2026-09-02 training implementation remains unchanged. This runner
reuses standardized RNA and ATAC as encoder inputs while replacing only the
reconstruction targets with the corresponding nonnegative log-normalized
matrices. All other training behavior is delegated to the frozen source.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


EXPECTED_TRAIN_SHA256 = (
    "082bd87e6ce4021479fc42a61690229061a74f3208fb25e36206c73e5ff3b109"
)
TARGET_CONTRACT = "log1p_library_normalized_nonnegative"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inverse_standardize(
    values: np.ndarray | torch.Tensor,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    center = np.asarray(mean, dtype=np.float32)
    spread = np.asarray(scale, dtype=np.float32)
    if array.ndim != 2 or center.shape != array.shape[1:] or spread.shape != center.shape:
        raise ValueError("scaler dimensions do not match the encoder matrix")
    if not np.isfinite(array).all() or not np.isfinite(center).all():
        raise ValueError("encoder matrix or scaler contains a non-finite value")
    if not np.isfinite(spread).all() or (spread <= 0).any():
        raise ValueError("scaler contains an invalid scale")
    target = array * spread[None, :] + center[None, :]
    minimum = float(target.min())
    if minimum < -2e-6:
        raise ValueError(f"inverse-standardized target is negative: {minimum}")
    return np.maximum(target, 0.0).astype(np.float32)


class TargetAlignedDataset(Dataset):
    def __init__(self, base: Dataset, scalers: dict[str, np.ndarray]) -> None:
        self.base = base
        self.x_rna_target = torch.from_numpy(
            inverse_standardize(
                base.x_rna, scalers["rna_mean"], scalers["rna_scale"]
            )
        )
        self.x_atac_target = torch.from_numpy(
            inverse_standardize(
                base.x_atac,
                scalers["gene_activity_mean"],
                scalers["gene_activity_scale"],
            )
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = dict(self.base[index])
        item["x_rna_target"] = self.x_rna_target[index]
        item["x_atac_target"] = self.x_atac_target[index]
        return item

    def __getattr__(self, name: str):
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)


def load_frozen_training(snapshot_root: Path):
    training_path = snapshot_root / "stage1" / "02_train.py"
    if not training_path.is_file():
        raise FileNotFoundError(training_path)
    observed = sha256_file(training_path)
    if observed != EXPECTED_TRAIN_SHA256:
        raise ValueError(
            f"frozen training source hash mismatch: {observed}"
        )

    source_package = types.ModuleType("src")
    source_package.__path__ = [str(snapshot_root)]
    sys.modules["src"] = source_package

    specification = importlib.util.spec_from_file_location(
        "clockvae_frozen_training", training_path
    )
    if specification is None or specification.loader is None:
        raise ImportError(training_path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def aligned_train_epoch(
    training,
    model,
    loader,
    optimizer,
    train_cfg,
    epoch,
    device,
    rng,
    anchor_idx,
    peak_phases,
) -> dict[str, float]:
    model.train()
    accum: dict[str, float] = {}
    n_total = 0
    lambda_clock = getattr(train_cfg, "lambda_clock", 0.0)
    if lambda_clock != 0.0:
        raise ValueError("the frozen comparison requires lambda_clock=0")

    for batch in loader:
        if model.use_rna and model.use_atac:
            use_atac = training.decide_use_atac(train_cfg.modality_dropout, rng)
        else:
            use_atac = model.use_atac

        x_rna = batch["x_rna"].to(device)
        x_atac = batch["x_atac"].to(device)
        rna_target = batch["x_rna_target"].to(device)
        atac_target = batch["x_atac_target"].to(device)
        cell_type = batch["cell_type_id"].to(device)
        condition = batch["condition_id"].to(device)
        sample_zt = batch["sample_zt"].to(device)

        output = model(
            x_rna,
            x_atac,
            cell_type,
            condition,
            use_atac=use_atac,
        )
        kl_weight = training.get_kl_weight(
            epoch,
            train_cfg.kl_warmup_epochs,
            train_cfg.kl_warmup_type,
        )
        loss, terms = training.compute_loss(
            x_rna_hat=output["x_rna_hat"],
            x_atac_hat=output["x_atac_hat"],
            theta_hat=output["theta_hat"],
            mu_rna=output.get("mu_rna", output["mu_joint"]),
            mu_atac=output.get(
                "mu_atac", output.get("mu_rna", output["mu_joint"])
            ),
            log_kappa_joint=output["log_kappa_joint"],
            x_rna_true=rna_target,
            x_atac_true=atac_target,
            sample_zt=sample_zt,
            cfg=train_cfg,
            kl_weight=kl_weight,
            both_modalities=use_atac,
            anchor_idx=None,
            peak_phases=None,
        )
        if not math.isfinite(loss.item()):
            training.logger.warning("Non-finite loss=%.4f, skip", loss.item())
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        terms["kappa_mean"] = torch.exp(output["log_kappa_joint"]).mean().item()
        terms["kl_weight"] = kl_weight
        rna_metrics = training.recon_metrics(output["x_rna_hat"], rna_target)
        atac_metrics = training.recon_metrics(output["x_atac_hat"], atac_target)
        terms["rna_rmse"] = rna_metrics["rmse"]
        terms["rna_nll"] = rna_metrics["nll"]
        terms["atac_rmse"] = atac_metrics["rmse"]
        terms["atac_nll"] = atac_metrics["nll"]

        n_batch = x_rna.shape[0]
        for key, value in terms.items():
            accum[key] = accum.get(key, 0.0) + float(value) * n_batch
        n_total += n_batch

    return {key: value / max(n_total, 1) for key, value in accum.items()}


@torch.no_grad()
def aligned_validate(
    training,
    model,
    loader,
    train_cfg,
    epoch,
    device,
    anchor_idx,
    peak_phases,
) -> dict[str, float]:
    model.eval()
    accum: dict[str, float] = {}
    n_total = 0
    mae_sum = 0.0
    rmse_sum = 0.0
    n_phase = 0
    if getattr(train_cfg, "lambda_clock", 0.0) != 0.0:
        raise ValueError("the frozen comparison requires lambda_clock=0")

    for batch in loader:
        x_rna = batch["x_rna"].to(device)
        x_atac = batch["x_atac"].to(device)
        rna_target = batch["x_rna_target"].to(device)
        atac_target = batch["x_atac_target"].to(device)
        cell_type = batch["cell_type_id"].to(device)
        condition = batch["condition_id"].to(device)
        sample_zt = batch["sample_zt"].to(device)
        theta_true = batch["theta_true"].to(device)

        output = model(
            x_rna,
            x_atac,
            cell_type,
            condition,
            use_atac=model.use_atac,
        )
        kl_weight = training.get_kl_weight(
            epoch,
            train_cfg.kl_warmup_epochs,
            train_cfg.kl_warmup_type,
        )
        _, terms = training.compute_loss(
            x_rna_hat=output["x_rna_hat"],
            x_atac_hat=output["x_atac_hat"],
            theta_hat=output["theta_hat"],
            mu_rna=output.get("mu_rna", output["mu_joint"]),
            mu_atac=output.get(
                "mu_atac", output.get("mu_rna", output["mu_joint"])
            ),
            log_kappa_joint=output["log_kappa_joint"],
            x_rna_true=rna_target,
            x_atac_true=atac_target,
            sample_zt=sample_zt,
            cfg=train_cfg,
            kl_weight=kl_weight,
            both_modalities=model.use_atac,
            anchor_idx=None,
            peak_phases=None,
        )

        rna_metrics = training.recon_metrics(output["x_rna_hat"], rna_target)
        atac_metrics = training.recon_metrics(output["x_atac_hat"], atac_target)
        terms["rna_rmse"] = rna_metrics["rmse"]
        terms["rna_nll"] = rna_metrics["nll"]
        terms["atac_rmse"] = atac_metrics["rmse"]
        terms["atac_nll"] = atac_metrics["nll"]

        n_batch = x_rna.shape[0]
        for key, value in terms.items():
            accum[key] = accum.get(key, 0.0) + float(value) * n_batch
        n_total += n_batch

        valid = theta_true.squeeze() > -0.5
        if valid.sum() > 0:
            n_valid = int(valid.sum())
            mae_value = training.circular_mae_hours(
                output["theta_hat"][valid], theta_true.squeeze()[valid]
            )
            rmse_value = training.circular_rmse_hours(
                output["theta_hat"][valid], theta_true.squeeze()[valid]
            )
            mae_sum += mae_value.item() * n_valid
            rmse_sum += rmse_value.item() * n_valid
            n_phase += n_valid

    metrics = {key: value / max(n_total, 1) for key, value in accum.items()}
    if n_phase > 0:
        metrics["val_mae_h"] = mae_sum / n_phase
        metrics["val_rmse_h"] = rmse_sum / n_phase
    return metrics


def parse_wrapper_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    known, remaining = parser.parse_known_args()
    return known, remaining


def main() -> None:
    wrapper_args, remaining = parse_wrapper_args()
    contract = json.loads(wrapper_args.contract.read_text(encoding="utf-8"))
    training = load_frozen_training(wrapper_args.snapshot_root.resolve())
    original_loader = training.load_real_data
    scaler_path = Path(contract["frozen_inputs"]["scalers"]["path"])
    with np.load(scaler_path) as scaler_file:
        scalers = {name: scaler_file[name].copy() for name in scaler_file.files}

    def load_aligned(*args, **kwargs):
        return TargetAlignedDataset(original_loader(*args, **kwargs), scalers)

    training.load_real_data = load_aligned
    training.train_epoch = lambda *args, **kwargs: aligned_train_epoch(
        training, *args, **kwargs
    )
    training.validate = lambda *args, **kwargs: aligned_validate(
        training, *args, **kwargs
    )

    original_argv = sys.argv
    try:
        sys.argv = [str(wrapper_args.snapshot_root / "stage1" / "02_train.py"), *remaining]
        train_args = training.parse_args()
    finally:
        sys.argv = original_argv

    if train_args.data_mode != "real" or train_args.resume or train_args.seed != 42:
        raise ValueError("the sensitivity contract requires real data, seed 42, and no resume")
    train_args.reconstruction_target_contract = TARGET_CONTRACT
    train_args.frozen_training_sha256 = EXPECTED_TRAIN_SHA256
    training.train(train_args)

    run_dir = Path(train_args.run_dir).resolve()
    target_manifest = {
        "schema_version": "1.0",
        "status": "TRAINING_COMPLETE_PENDING_INFERENCE_AND_COMPARISON",
        "intervention": "reconstruction targets only",
        "encoder_inputs": ["X_rna_scaled", "X_atac_scaled"],
        "reconstruction_targets": {
            "RNA": "inverse-standardized frozen log1p library-normalized RNA",
            "ATAC": "inverse-standardized frozen log1p library-normalized gene activity",
        },
        "decoder_output": "Softplus",
        "frozen_training_source": {
            "path": str((wrapper_args.snapshot_root / "stage1" / "02_train.py").resolve()),
            "sha256": EXPECTED_TRAIN_SHA256,
        },
        "experiment_contract": contract,
    }
    (run_dir / "reconstruction_target_contract.json").write_text(
        json.dumps(target_manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
