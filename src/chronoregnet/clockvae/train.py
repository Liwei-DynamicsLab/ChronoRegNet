"""Train ClockVAE on the registered synthetic array contract."""
from __future__ import annotations
import sys

# Keep UTF-8 output stable in PowerShell, redirected logs and IDE terminals.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(
            encoding="utf-8",
            errors="replace",
            line_buffering=True)

import argparse
import hashlib
import random
from dataclasses import asdict
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)


from .config import (
    get_model_config,
    get_train_config,
    configure_phase_supervision,
    apply_ablation_env,
    enforce_modality_loss_contract,
    ZT_HOURS,
)
from .data_loader import (
    load_synthetic_data_full)
from . import checkpoint_pickle
from .model import ClockVAE
from .losses import (
    compute_loss,
    get_kl_weight,
    circular_mae_hours,
    circular_rmse_hours,
)

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)"
              "-7s  %(message)s",
    datefmt = "%H:%M:%S",
    stream  = sys.stdout,
    force   = True,
)
logger = logging.getLogger(__name__)

CHECKPOINT_SELECTION_METRIC = "val_total_loss_post_kl_warmup"
CHECKPOINT_MIN_DELTA = 1e-4


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(
        model: torch.nn.Module) -> int:
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad)


def get_current_lr(
        optimizer: torch.optim.Optimizer,
) -> float:
    return optimizer.param_groups[0]["lr"]


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def capture_state(rng, history, best_loss, best_mae, best_epoch, patience, contract):
    return dict(python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                dropout_rng=rng.bit_generator.state, history=list(history),
                best_loss=best_loss, best_mae=best_mae, best_epoch=best_epoch,
                patience=patience, contract=contract)


def restore_state(state, rng, contract):
    required = {'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng', 'dropout_rng',
                'history', 'best_loss', 'best_mae', 'best_epoch', 'patience', 'contract'}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Legacy checkpoint lacks a complete continuation state")
    if state['contract'] != contract:
        raise ValueError("Resume input, configuration, split or source contract differs")
    if (state['cuda_rng'] is not None) != torch.cuda.is_available():
        raise ValueError("Resume requires the original CPU/CUDA execution mode")
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if state['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda_rng']])
    rng.bit_generator.state = state['dropout_rng']


def resume_contract(args, model_cfg, train_cfg, train_idx, val_idx):
    paths = sorted(path for path in Path(train_cfg.data_dir).iterdir()
                   if path.is_file() and path.suffix in {'.npy', '.txt', '.h5ad'})
    if args.data_mode == 'real' and args.real_h5ad:
        paths.append(Path(args.real_h5ad))
    paths.extend(Path(__file__).parent.glob('*.py'))
    hashes = {}
    for path in sorted(set(paths)):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        hashes[str(path.resolve())] = digest.hexdigest()
    return dict(model=asdict(model_cfg), training=asdict(train_cfg), seed=args.seed,
                hashes=hashes, train_indices=train_idx.tolist(), val_indices=val_idx.tolist(),
                torch_version=str(torch.__version__))


def save_checkpoint(model, optimizer, scheduler, epoch, metrics, path,
                    model_cfg=None, train_cfg=None, n_conditions=1, continuation=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(dict(epoch=epoch, optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), metrics=finite_json(metrics),
                    model_state_dict=model.state_dict(), model_cfg=model_cfg,
                    train_cfg=train_cfg, n_conditions=n_conditions,
                    continuation=continuation), temporary)
    os.replace(temporary, path)


def load_checkpoint(model, optimizer, scheduler, path, device):
    # Registered checkpoints contain trusted local configuration objects.
    ckpt = torch.load(path, map_location=device, weights_only=False, pickle_module=checkpoint_pickle)
    if ckpt.get('continuation') is None:
        raise ValueError("Legacy checkpoint cannot provide exact continuation; retain it for inference")
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    return ckpt['epoch'], ckpt['metrics'], ckpt['continuation']


def decide_use_atac(
        modality_dropout: float,
        rng: np.random.Generator,
) -> bool:
    return rng.random() >= modality_dropout


def validate_anchor_nonzero(
        dataset,
        anchor_end: int,
        anchor_names: list[str],
        n_sample: int = 2000,
) -> None:
    """Validate sparse anchor columns without comparing them to background HVGs."""
    if anchor_end < 1 or anchor_end > dataset.x_rna.shape[1]:
        raise ValueError(
            f"Invalid anchor_end={anchor_end} for "
            f"RNA dimension {dataset.x_rna.shape[1]}")
    if len(anchor_names) != anchor_end:
        raise ValueError(
            "anchor name/count mismatch: "
            f"names={len(anchor_names)}, columns={anchor_end}")

    n = min(n_sample, len(dataset))
    sample_idx = np.linspace(
        0, len(dataset) - 1,
        num=n, dtype=np.int64)
    if getattr(dataset, "x_rna_raw", None) is not None:
        x_sub = np.asarray(dataset.x_rna_raw)[
            sample_idx, :anchor_end]
    else:
        x_sub = dataset.x_rna[
            sample_idx.tolist(), :anchor_end].numpy()
    if not np.isfinite(x_sub).all():
        raise RuntimeError(
            "anchor columns contain non-finite values")

    detection = (x_sub > 0).mean(axis=0)
    missing = [
        anchor_names[index]
        for index, rate in enumerate(detection)
        if rate == 0]
    logger.info(
        "anchor detection (representative n=%d): "
        "min=%.3f median=%.3f max=%.3f",
        n,
        float(detection.min()),
        float(np.median(detection)),
        float(detection.max()))
    if missing:
        raise RuntimeError(
            "anchor columns with zero observations: "
            + ", ".join(missing))


def split_by_celltype(
        dataset,
        val_ratio: float = 0.5,
        seed:      int   = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(val_ratio) or not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be finite and strictly between zero and one")
    if len(dataset) < 2:
        raise ValueError("At least two cells are required for a train/validation split")
    ct_labels  = dataset.ct_labels.numpy()
    sample_zt  = dataset.sample_zt.numpy()
    unique_cts = np.unique(ct_labels)
    rng        = np.random.default_rng(seed)
    train_list, val_list = [], []

    logger.info(
        "Random split stratified by cell type; "
        "val_ratio=%.2f", val_ratio)
    for ct in sorted(unique_cts):
        ct_mask  = np.where(
            ct_labels == ct)[0]
        n_ct     = len(ct_mask)
        if n_ct < 2:
            raise ValueError(f"Cell type {ct} has fewer than two cells")
        shuffled = rng.permutation(ct_mask)
        n_val    = min(
            max(1, int(n_ct * val_ratio)),
            n_ct - 1)
        val_list.extend(
            shuffled[:n_val].tolist())
        train_list.extend(
            shuffled[n_val:].tolist())
        logger.info(
            "  CT%d: total=%d  "
            "train=%d  val=%d",
            int(ct)+1, n_ct,
            n_ct-n_val, n_val)

    train_idx = np.array(train_list)
    val_idx   = np.array(val_list)
    if set(train_idx) & set(val_idx):
        raise ValueError("Train and validation cells overlap")

    train_zts = sorted(np.unique(
        sample_zt[train_idx]).tolist())
    val_zts   = sorted(np.unique(
        sample_zt[val_idx]).tolist())
    if train_zts != val_zts:
        raise ValueError(f"ZT coverage differs: train={train_zts}; val={val_zts}")
    logger.info(
        "ZT coverage verified: %s",
        train_zts)
    logger.info(
        "Split complete: train=%d  val=%d",
        len(train_idx), len(val_idx))
    return train_idx, val_idx


def recon_metrics(
        x_hat:  torch.Tensor,
        x_true: torch.Tensor,
) -> dict[str, float]:
    with torch.no_grad():
        mse  = (x_hat - x_true).pow(2).mean()
        rmse = mse.sqrt().item()
        nll  = (0.5 * mse).item()
    return {"rmse": rmse, "nll": nll}


def train_epoch(
        model:       ClockVAE,
        loader:      DataLoader,
        optimizer:   torch.optim.Optimizer,
        train_cfg,
        epoch:       int,
        device:      torch.device,
        rng:         np.random.Generator,
        anchor_idx:  torch.Tensor,
        peak_phases: torch.Tensor,
) -> dict:
    model.train()
    accum, n_total = {}, 0

    lambda_clock = getattr(
        train_cfg, "lambda_clock", 0.0)

    for batch in loader:
        # modality dropout：


        if model.use_rna and model.use_atac:

            use_atac = decide_use_atac(
                train_cfg.modality_dropout, rng)
        else:

            use_atac = model.use_atac

        x_rna  = batch["x_rna"].to(device)
        x_atac = batch["x_atac"].to(device)
        ct     = batch["cell_type_id"].to(
            device)
        cond   = batch["condition_id"].to(
            device)
        szt    = batch["sample_zt"].to(device)

        out  = model(
            x_rna, x_atac,
            ct, cond,
            use_atac=use_atac)
        kl_w = get_kl_weight(
            epoch,
            train_cfg.kl_warmup_epochs,
            train_cfg.kl_warmup_type)

        loss, terms = compute_loss(
            x_rna_hat       = out["x_rna_hat"],
            x_atac_hat      = out["x_atac_hat"],
            theta_hat       = out["theta_hat"],
            mu_rna          = out.get(
                "mu_rna",
                out["mu_joint"]),
            mu_atac         = out.get(
                "mu_atac",
                out.get(
                    "mu_rna",
                    out["mu_joint"])),
            log_kappa_joint = out[
                "log_kappa_joint"],
            x_rna_true      = x_rna,
            x_atac_true     = x_atac,
            sample_zt       = szt,
            cfg             = train_cfg,
            kl_weight       = kl_w,
            both_modalities = use_atac,
            anchor_idx      = (
                anchor_idx
                if lambda_clock > 0
                else None),
            peak_phases     = (
                peak_phases
                if lambda_clock > 0
                else None),
        )

        if not math.isfinite(loss.item()):
            raise FloatingPointError("Non-finite training loss; optimizer step was not run")

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0, error_if_nonfinite=True)
        optimizer.step()

        terms["kappa_mean"] = torch.exp(
            out["log_kappa_joint"]
        ).mean().item()
        terms["kl_weight"] = kl_w

        rm_rna  = recon_metrics(
            out["x_rna_hat"],  x_rna)
        terms["rna_rmse"]  = rm_rna["rmse"]
        terms["rna_nll"]   = rm_rna["nll"]
        if x_atac.shape[1]:
            rm_atac = recon_metrics(out["x_atac_hat"], x_atac)
            terms["atac_rmse"] = rm_atac["rmse"]
            terms["atac_nll"] = rm_atac["nll"]

        n = x_rna.shape[0]
        for k, v in terms.items():
            value = float(v)
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite epoch metric: {k}")
            accum[k] = accum.get(k, 0.0) + (value**2 if k.endswith("_rmse") else value) * n
        n_total += n

    if n_total == 0:
        raise ValueError("Training loader yielded no cells")
    return {k: math.sqrt(v / n_total) if k.endswith("_rmse") else v / n_total
            for k, v in accum.items()}


@torch.no_grad()
def validate(
        model:       ClockVAE,
        loader:      DataLoader,
        train_cfg,
        epoch:       int,
        device:      torch.device,
        anchor_idx:  torch.Tensor,
        peak_phases: torch.Tensor,
) -> dict:
    model.eval()
    accum, n_total       = {}, 0
    mae_sum, rmse_sum, n_mae = 0.0, 0.0, 0

    lambda_clock = getattr(
        train_cfg, "lambda_clock", 0.0)

    for batch in loader:
        x_rna  = batch["x_rna"].to(device)
        x_atac = batch["x_atac"].to(device)
        ct     = batch["cell_type_id"].to(
            device)
        cond   = batch["condition_id"].to(
            device)
        szt    = batch["sample_zt"].to(device)
        theta_true = batch["theta_true"].to(
            device)


        out = model(
            x_rna, x_atac,
            ct, cond,
            use_atac=model.use_atac)

        kl_w = get_kl_weight(
            epoch,
            train_cfg.kl_warmup_epochs,
            train_cfg.kl_warmup_type)


        _, terms = compute_loss(
            x_rna_hat       = out["x_rna_hat"],
            x_atac_hat      = out["x_atac_hat"],
            theta_hat       = out["theta_hat"],
            mu_rna          = out.get(
                "mu_rna",
                out["mu_joint"]),
            mu_atac         = out.get(
                "mu_atac",
                out.get(
                    "mu_rna",
                    out["mu_joint"])),
            log_kappa_joint = out[
                "log_kappa_joint"],
            x_rna_true      = x_rna,
            x_atac_true     = x_atac,
            sample_zt       = szt,
            cfg             = train_cfg,
            kl_weight       = kl_w,
            both_modalities = model.use_atac,
            anchor_idx      = (
                anchor_idx
                if lambda_clock > 0
                else None),
            peak_phases     = (
                peak_phases
                if lambda_clock > 0
                else None),
        )

        rm_rna  = recon_metrics(
            out["x_rna_hat"],  x_rna)
        terms["rna_rmse"]  = rm_rna["rmse"]
        terms["rna_nll"]   = rm_rna["nll"]
        if x_atac.shape[1]:
            rm_atac = recon_metrics(out["x_atac_hat"], x_atac)
            terms["atac_rmse"] = rm_atac["rmse"]
            terms["atac_nll"] = rm_atac["nll"]

        n = x_rna.shape[0]
        for k, v in terms.items():
            value = float(v)
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite epoch metric: {k}")
            accum[k] = accum.get(k, 0.0) + (value**2 if k.endswith("_rmse") else value) * n
        n_total += n

        valid_mask = (
            theta_true.reshape(-1) > -0.5)
        if valid_mask.sum() > 0:
            n_valid  = int(valid_mask.sum())
            mae_val  = circular_mae_hours(
                out["theta_hat"][valid_mask],
                theta_true.reshape(-1)[
                    valid_mask])
            rmse_val = circular_rmse_hours(
                out["theta_hat"][valid_mask],
                theta_true.reshape(-1)[
                    valid_mask])
            mae_sum  += (
                mae_val.item()  * n_valid)
            rmse_sum += (
                rmse_val.item()**2 * n_valid)
            n_mae    += n_valid

    if n_total == 0:
        raise ValueError("Validation loader yielded no cells")
    metrics = {k: math.sqrt(v / n_total) if k.endswith("_rmse") else v / n_total
               for k, v in accum.items()}
    if n_mae > 0:
        metrics["val_mae_h"]  = (
            mae_sum  / n_mae)
        metrics["val_rmse_h"] = (
            math.sqrt(rmse_sum / n_mae))
    return metrics


def _train(args):
    if args.data_mode != "synthetic":
        raise ValueError("The generic trainer supports synthetic inputs only; use the biological-validation reproduction entry in reproduce/liver/README.md")
    set_seed(args.seed)
    requested_device = getattr(args, "device", "auto")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device == "auto" else requested_device)

    model_cfg = get_model_config(
        args.species,
        n_celltypes_override=(7 if args.data_mode == "real" else None))
    train_cfg = get_train_config(args.species)

    for argument, field in (("epochs", "max_epochs"), ("batch_size", "batch_size"),
                            ("kl_warmup_epochs", "kl_warmup_epochs")):
        value = getattr(args, argument, None)
        if value is not None:
            minimum = 0 if field == "kl_warmup_epochs" else 1
            if value < minimum:
                raise ValueError(f"{argument} must be at least {minimum}")
            setattr(train_cfg, field, value)
    hidden_dims = getattr(args, "hidden_dims", None)
    if hidden_dims is not None:
        if not hidden_dims or any(width < 1 for width in hidden_dims):
            raise ValueError("hidden_dims must contain positive layer widths")
        model_cfg.hidden_dims = list(hidden_dims)


    apply_ablation_env(train_cfg)
    if getattr(args, "rna_only", False):
        train_cfg.use_rna = True
        train_cfg.use_atac = False
        train_cfg.use_poe = False

    phase_supervision = configure_phase_supervision(
        train_cfg,
        data_mode=args.data_mode,
        lambda_reg=args.lambda_reg,
        lambda_anch=args.lambda_anch,
        kappa_zt=args.kappa_zt,
        allow_per_cell_sample_zt=args.allow_per_cell_sample_zt,
    )

    if args.data_dir:
        train_cfg.data_dir = args.data_dir

    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        if (args.data_mode == "real" and run_dir.exists()
                and any(run_dir.iterdir()) and not args.resume):
            raise FileExistsError(
                "refusing to overwrite a non-empty real-data run directory: "
                f"{run_dir}")
        train_cfg.result_dir = str(run_dir)
        train_cfg.checkpoint_dir = str(run_dir / "checkpoints")
        train_cfg.log_dir = str(run_dir / "logs")

    RESULT_DIR = Path(train_cfg.result_dir)
    CKPT_DIR   = Path(train_cfg.checkpoint_dir)
    VIZ_DIR    = Path(
        os.environ.get(
            "ABLATION_VIZ_DIR",
            str(RESULT_DIR / "figures")))

    resume_path = CKPT_DIR / "last_checkpoint.pt"
    if args.resume and not resume_path.is_file():
        raise FileNotFoundError("Requested resume checkpoint does not exist")
    if not args.resume:
        for path in (RESULT_DIR, CKPT_DIR, VIZ_DIR, Path(train_cfg.log_dir)):
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise FileExistsError(f"Refusing to reuse a nonempty training output: {path}")
    RESULT_DIR.mkdir(
        parents=True, exist_ok=True)
    CKPT_DIR.mkdir(
        parents=True, exist_ok=True)
    VIZ_DIR.mkdir(
        parents=True, exist_ok=True)

    for d in [train_cfg.checkpoint_dir,
              train_cfg.log_dir,
              train_cfg.result_dir]:
        os.makedirs(d, exist_ok=True)

    log_path = Path(train_cfg.log_dir) / "training.log"
    file_handler = logging.FileHandler(
        log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(file_handler)

    for warning_text in phase_supervision["warnings"]:
        logger.warning("Phase-supervision audit: %s", warning_text)


    # sample-ZT phase supervision remains identical across ablation arms.
    enforce_modality_loss_contract(train_cfg)
    if not train_cfg.use_rna:
        logger.info("RNA disabled: lambda_rna=0")
    if not train_cfg.use_atac:
        logger.info("ATAC disabled: lambda_atac=0")
    if not (train_cfg.use_rna and train_cfg.use_atac):
        logger.info("Single-modality mode: lambda_cons=0")
    elif not train_cfg.use_poe:
        logger.info(
            "Late-concatenation fusion retains lambda_cons=%.3g",
            train_cfg.lambda_cons)


    print("=" * 60)
    print("  ClockVAE  Training")
    print("=" * 60)
    print(f"  Species        : {args.species}")
    print(f"  Data mode      : {args.data_mode}")
    print(f"  Device         : {device}")
    print(f"  Seed           : {args.seed}")
    print(f"  Data directory : {Path(train_cfg.data_dir).resolve()}")
    print(f"  Run directory  : {RESULT_DIR.resolve()}")
    print(f"  Checkpoints    : {CKPT_DIR.resolve()}")
    print(f"  Training log   : {log_path.resolve()}")
    print(f"  rna_dim        : "
          f"{model_cfg.rna_dim}")
    print(f"  ga_dim         : "
          f"{model_cfg.ga_dim}")
    print(f"  n_celltypes    : "
          f"{model_cfg.n_celltypes}")
    print(f"  ZT points      : {ZT_HOURS}")
    print(f"  use_rna        : "
          f"{train_cfg.use_rna}")
    print(f"  use_atac       : "
          f"{train_cfg.use_atac}")
    print(f"  use_poe        : "
          f"{train_cfg.use_poe}")
    print(f"  Batch size     : "
          f"{train_cfg.batch_size}")
    print(f"  Max epochs     : "
          f"{train_cfg.max_epochs}")
    print(f"  val_ratio      : "
          f"{train_cfg.val_ratio}"
          f"  (random split stratified by cell type)")
    print(f"  KL warmup      : "
          f"{train_cfg.kl_warmup_epochs}"
          f" ({train_cfg.kl_warmup_type})")
    print(f"  Patience       : "
          f"{train_cfg.patience}"
          f"  (×eval_every="
          f"{train_cfg.eval_every}"
          f" = "
          f"{train_cfg.patience * train_cfg.eval_every}"
          f" epochs without improvement before stopping)")
    print(f"  modality_drop  : "
          f"{train_cfg.modality_dropout}")

    print(f"  lam_rna={train_cfg.lambda_rna}"
          f"  lam_atac={train_cfg.lambda_atac}"
          f"  lam_kl={train_cfg.lambda_kl}")
    print(f"  lam_anch="
          f"{train_cfg.lambda_anch}"
          f"  kappa_zt="
          f"{train_cfg.kappa_zt}"
          f"  lam_cons="
          f"{train_cfg.lambda_cons}"
          f"  lam_unif="
          f"{train_cfg.lambda_unif}"
          f"  lam_reg="
          f"{train_cfg.lambda_reg}")
    print(f"  phase supervision: {phase_supervision['mode']}"
          f"  effective_group_anchor="
          f"{phase_supervision['effective_group_anchor_strength']}")
    print("=" * 60)


    logger.info(
        "Loading data from %s ...",
        train_cfg.data_dir)
    dataset = load_synthetic_data_full(train_cfg.data_dir, use_atac=train_cfg.use_atac)
    logger.info(
        "Total cells: %d", len(dataset))

    gene_names_path = (
        Path(train_cfg.data_dir) / "gene_names.txt")
    if not gene_names_path.is_file():
        raise FileNotFoundError(
            f"Missing Stage1 feature names: {gene_names_path}")
    feature_names = [
        line.strip()
        for line in gene_names_path.read_text(
            encoding="utf-8-sig").splitlines()
        if line.strip()]
    if len(feature_names) != dataset.x_rna.shape[1]:
        raise ValueError(
            "gene_names.txt is not aligned with Stage1 RNA: "
            f"names={len(feature_names)}, "
            f"features={dataset.x_rna.shape[1]}")


    preset = getattr(
        train_cfg, "preset_val_idx", "")
    if preset and not os.path.isfile(preset):
        raise FileNotFoundError(f"Configured validation split does not exist: {preset}")
    if args.data_mode == "real":
        if "split" not in dataset.cell_meta:
            raise KeyError("real-data H5AD lacks the frozen split column")
        split_values = dataset.cell_meta[
            "split"].astype(str).to_numpy()
        train_idx = np.flatnonzero(
            split_values == "train").astype(np.int64)
        val_idx = np.flatnonzero(
            split_values == "val").astype(np.int64)
        if len(train_idx) + len(val_idx) != len(dataset):
            raise ValueError(
                "real-data split column must contain only train/val")
        logger.info(
            "Using frozen real-data split from H5AD "
            "(train=%d val=%d)", len(train_idx), len(val_idx))
    elif preset and os.path.exists(preset):
        val_idx   = np.load(preset, allow_pickle=False)
        if (val_idx.ndim != 1 or not np.issubdtype(val_idx.dtype, np.integer) or
                len(np.unique(val_idx)) != len(val_idx) or np.any(val_idx < 0) or
                np.any(val_idx >= len(dataset))):
            raise ValueError("Preset validation indices must be unique, in-range integers")
        all_idx   = np.arange(len(dataset))
        val_set_s = set(val_idx.tolist())
        train_idx = np.array([
            i for i in all_idx
            if i not in val_set_s])
        logger.info(
            "Reuse val_idx: %s  "
            "(train=%d val=%d)",
            preset,
            len(train_idx),
            len(val_idx))
    else:
        train_idx, val_idx = (
            split_by_celltype(
                dataset,
                val_ratio=train_cfg.val_ratio,
                seed=args.seed))


    if not len(train_idx) or not len(val_idx):
        raise ValueError("Both train and validation subsets must contain cells")
    logger.info("Saving train/val splits ...")

    def save_split(
            idx: np.ndarray,
            name: str) -> None:
        cond = (
            dataset.condition_ids[idx].numpy()
            if hasattr(
                dataset, "condition_ids")
            else np.zeros(
                len(idx),
                dtype=np.int32))

        theta = dataset.theta_true[
            idx].numpy()

        data = {
            "x_rna"       : dataset.x_rna[
                idx].numpy(),
            "theta_true"  : theta,
            "t_true_h"    : np.where(
                theta >= 0,
                theta / (2 * np.pi) * 24.0,
                np.nan,
            ).astype(np.float32),
            "cell_type_id": dataset.ct_labels[
                idx].numpy(),
            "sample_id"   : dataset.sample_ids[
                idx].numpy(),
            "sample_zt"   : dataset.sample_zt[
                idx].numpy(),
            "condition_id": cond,
        }
        if dataset.has_atac:
            data["x_atac"] = dataset.x_atac[idx].numpy()
        for key in ("x_rna_raw", "x_atac_raw"):
            raw = getattr(dataset, key, None)
            if raw is not None:
                data[key] = np.asarray(raw)[np.asarray(idx)]
        data["raw_counts_available"] = np.array([
            getattr(dataset, key, None) is not None for key in ("x_rna_raw", "x_atac_raw")])
        save_path = os.path.join(
            train_cfg.result_dir,
            f"{name}_data.npz")
        np.savez_compressed(
            save_path, **data)
        logger.info(
            "%s_data.npz → %s  (n=%d)",
            name, save_path, len(idx))


    train_set = Subset(dataset, train_idx)
    val_set   = Subset(dataset, val_idx)

    train_loader = DataLoader(
        train_set,
        batch_size  = train_cfg.batch_size,
        shuffle     = True,
        num_workers = train_cfg.num_workers,
        pin_memory  = False)
    val_loader = DataLoader(
        val_set,
        batch_size  = train_cfg.batch_size,
        shuffle     = False,
        num_workers = train_cfg.num_workers,
        pin_memory  = False)
    logger.info(
        "train=%d (%d batches)"
        " | val=%d (%d batches)",
        len(train_set), len(train_loader),
        len(val_set),   len(val_loader))

    val_idx_path = os.path.join(
        train_cfg.result_dir,
        "val_idx.npy")
    logger.info(
        "val_idx → %s  (n=%d)",
        val_idx_path, len(val_idx))


    na = model_cfg.n_marker
    anchor_genes = feature_names[:na]
    validate_anchor_nonzero(
        dataset, na, anchor_genes)

    anchor_idx_t = torch.arange(
        na, dtype=torch.long).to(device)
    lambda_clock = getattr(
        train_cfg, "lambda_clock", 0.0)
    if lambda_clock > 0:
        peak_hours = model_cfg.anchor_peak_hours
        missing_peak_times = [
            gene for gene in anchor_genes
            if gene not in peak_hours]
        if missing_peak_times:
            raise ValueError(
                "lambda_clock > 0 requires explicit peak times for "
                "the data-defined clock features: "
                + ", ".join(missing_peak_times))
        peak_phases_t = torch.tensor(
            [peak_hours[gene] / 24.0
             * 2.0 * math.pi
             for gene in anchor_genes],
            dtype=torch.float32).to(device)
    else:
        peak_phases_t = torch.zeros(
            na, dtype=torch.float32,
            device=device)
    logger.info(
        "data-defined clock features: [0:%d]  %s ... %s "
        "| lambda_clock=%.3g",
        na,
        anchor_genes[:3],
        anchor_genes[-2:],
        lambda_clock)


    model = ClockVAE.from_train_config(
        model_cfg    = model_cfg,
        train_cfg    = train_cfg,
        n_conditions = 1,
    ).to(device)

    logger.info("Model: %s", model)
    logger.info(
        "Modality config: %s",
        model.modality_info())
    logger.info(
        "ClockVAE  params=%s",
        f"{count_parameters(model):,}")
    logger.info(
        "encoder hidden : %s",
        model_cfg.hidden_dims)
    logger.info(
        "decoder hidden : %s",
        model_cfg.decoder_hidden_dims)


    optimizer = optim.AdamW(
        model.parameters(),
        lr           = train_cfg.lr,
        weight_decay = train_cfg.weight_decay)

    warmup = LinearLR(
        optimizer,
        start_factor = 0.1,
        end_factor   = 1.0,
        total_iters  = 10)
    cosine = CosineAnnealingLR(
        optimizer,
        T_max   = max(
            train_cfg.max_epochs - 10, 1),
        eta_min = 1e-6)
    scheduler = SequentialLR(
        optimizer,
        schedulers = [warmup, cosine],
        milestones = [10])

    selection_start_epoch = (
        1
        if (train_cfg.kl_warmup_type == "none"
            or train_cfg.kl_warmup_epochs <= 0)
        else train_cfg.kl_warmup_epochs + 1)
    if train_cfg.max_epochs < selection_start_epoch:
        raise ValueError(
            "max_epochs must reach the checkpoint-selection stage: "
            f"max_epochs={train_cfg.max_epochs}, "
            f"selection_start_epoch={selection_start_epoch}")


    start_epoch  = 0
    best_mae     = float("inf")
    best_loss    = float("inf")
    best_epoch   = 0
    patience_cnt = 0
    history: list[dict] = []

    rng = np.random.default_rng(args.seed)
    contract = resume_contract(args, model_cfg, train_cfg, train_idx, val_idx)
    if args.resume:
        start_epoch, previous_metrics, state = load_checkpoint(
            model, optimizer, scheduler, resume_path, device)
        restore_state(state, rng, contract)
        history = state['history']
        best_mae, best_loss = state['best_mae'], state['best_loss']
        best_epoch, patience_cnt = state['best_epoch'], state['patience']
        if not history or history[-1]['epoch'] != start_epoch:
            raise ValueError("Continuation history does not match the saved epoch")
        if start_epoch >= train_cfg.max_epochs or patience_cnt >= train_cfg.patience:
            raise ValueError("The saved training schedule has already completed")

    (RESULT_DIR / "phase_supervision_audit.json").write_text(
        json.dumps(phase_supervision, ensure_ascii=False, indent=2),
        encoding="utf-8")
    shutil.copy2(
        gene_names_path,
        Path(train_cfg.result_dir) / "gene_names.txt")
    save_split(train_idx, "train")
    save_split(val_idx,   "val")
    np.save(val_idx_path, val_idx)

    with open(os.path.join(
            train_cfg.result_dir,
            "run_args.json"),
            "w",
            encoding="utf-8") as f:
        json.dump(
            vars(args), f, indent=2)

    logger.info(
        "Training start  "
        "(max_epochs=%d  patience=%d"
        "  → %d epochs without improvement before stopping)",
        train_cfg.max_epochs,
        train_cfg.patience,
        train_cfg.patience
        * train_cfg.eval_every)
    logger.info(
        "Checkpoint selection starts at epoch %d after KL warm-up; "
        "theta_true remains report-only.",
        selection_start_epoch)


    val_loss = float("inf")
    val_mae  = float("nan")

    for epoch in range(
            start_epoch,
            train_cfg.max_epochs):
        stop_training = False
        t0 = time.time()

        tm = train_epoch(
            model, train_loader,
            optimizer, train_cfg,
            epoch, device, rng,
            anchor_idx_t,
            peak_phases_t)

        scheduler.step()
        current_lr = get_current_lr(
            optimizer)

        do_val = (
            epoch % train_cfg.eval_every == 0
            or epoch == (
                train_cfg.max_epochs - 1))

        vm = (validate(
                  model, val_loader,
                  train_cfg, epoch,
                  device,
                  anchor_idx_t,
                  peak_phases_t)
              if do_val else {})

        elapsed  = time.time() - t0
        val_loss = vm.get(
            "total",     float("inf"))
        val_mae  = vm.get(
            "val_mae_h", float("nan"))
        val_rmse = vm.get(
            "val_rmse_h",float("nan"))


        if epoch % 10 == 0 or epoch == 0:
            print(
                f"Ep {epoch+1:03d}"
                f"/{train_cfg.max_epochs}"
                f" | trn="
                f"{tm.get('total',0):.4f}"
                f" | val={val_loss:.4f}"
                f" | mae={val_mae:.3f}h"
                f" | kap="
                f"{tm.get('kappa_mean',0):.3f}"
                f" | beta="
                f"{tm.get('kl_weight',0):.3f}"
                f" | lr={current_lr:.2e}"
                f" | {elapsed:.1f}s")
            if do_val:
                print(
                    f"  rna="
                    f"{tm.get('l_rna',0):.4f}"
                    f"  atac="
                    f"{tm.get('l_atac',0):.4f}"
                    f"  kl="
                    f"{tm.get('l_kl',0):.6f}"
                    f"  reg="
                    f"{tm.get('l_reg',0):.4f}"
                    f"  anch="
                    f"{tm.get('l_anchor',0):.4f}"
                    f"  cons="
                    f"{tm.get('l_cons',0):.4f}"
                    f"  unif="
                    f"{tm.get('l_unif',0):.4f}")
                print(
                    f"  [Recon trn]"
                    f" rna_rmse="
                    f"{tm.get('rna_rmse',0):.4f}"
                    f"  rna_nll="
                    f"{tm.get('rna_nll',0):.4f}"
                    f"  atac_rmse="
                    f"{tm.get('atac_rmse',float('nan')):.4f}"
                    f"  atac_nll="
                    f"{tm.get('atac_nll',float('nan')):.4f}")
                print(
                    f"  [Recon val]"
                    f" rna_rmse="
                    f"{vm.get('rna_rmse',0):.4f}"
                    f"  rna_nll="
                    f"{vm.get('rna_nll',0):.4f}"
                    f"  atac_rmse="
                    f"{vm.get('atac_rmse',float('nan')):.4f}"
                    f"  atac_nll="
                    f"{vm.get('atac_nll',float('nan')):.4f}")
                print(
                    f"  val_mae="
                    f"{val_mae:.3f}h"
                    f"  val_rmse="
                    f"{val_rmse:.3f}h")


        history.append({
            "epoch"        : epoch + 1,
            "trn_loss"     : tm.get(
                "total",     float("nan")),
            "val_loss"     : val_loss,
            "val_mae"      : val_mae,
            "val_rmse"     : val_rmse,
            "trn_rna_rmse" : tm.get(
                "rna_rmse",  float("nan")),
            "trn_rna_nll"  : tm.get(
                "rna_nll",   float("nan")),
            "trn_atac_rmse": tm.get(
                "atac_rmse", float("nan")),
            "trn_atac_nll" : tm.get(
                "atac_nll",  float("nan")),
            "val_rna_rmse" : vm.get(
                "rna_rmse",  float("nan")),
            "val_atac_rmse": vm.get(
                "atac_rmse", float("nan")),
            "val_rna_nll"  : vm.get(
                "rna_nll",   float("nan")),
            "val_atac_nll" : vm.get(
                "atac_nll",  float("nan")),
            "kappa_mean"   : tm.get(
                "kappa_mean",float("nan")),
            "l_kl"         : tm.get(
                "l_kl",      float("nan")),
            "l_reg"        : tm.get(
                "l_reg",     float("nan")),
            "l_anchor"     : tm.get(
                "l_anchor",  float("nan")),
            "l_cons"       : tm.get(
                "l_cons",    float("nan")),
            "lr"           : current_lr,
            "selection_eligible": bool(
                do_val and epoch + 1 >= selection_start_epoch),
        })


        selection_eligible = (
            do_val
            and epoch + 1 >= selection_start_epoch
            and math.isfinite(val_loss))
        if selection_eligible:
            if val_loss < best_loss - CHECKPOINT_MIN_DELTA:
                best_loss    = val_loss
                best_mae     = val_mae
                best_epoch   = epoch + 1
                patience_cnt = 0
                save_checkpoint(
                    model, optimizer,
                    scheduler,
                    epoch + 1,
                    {
                        "selection_metric": CHECKPOINT_SELECTION_METRIC,
                        "selection_value": best_loss,
                        "theta_true_used_for_selection": False,
                        "selection_start_epoch": selection_start_epoch,
                        "best_epoch": best_epoch,
                        "val_mae_h": best_mae,
                        "val_loss": best_loss,
                    },
                    train_cfg.best_ckpt_path,
                    model_cfg    = model_cfg,
                    train_cfg    = train_cfg,
                    n_conditions = 1
                    )
                print(
                    f"  ** best val loss="
                    f"{best_loss:.6f}"
                    f" (report-only MAE={best_mae:.4f}h)"
                    f" @ ep{epoch+1}")
            else:
                patience_cnt += 1
                if patience_cnt % 4 == 0:
                    print(
                        f"  [Patience] "
                        f"{patience_cnt}/"
                        f"{train_cfg.patience}"
                        f" | best_val_loss="
                        f"{best_loss:.6f}"
                        f" | remaining patience: "
                        f"{(train_cfg.patience - patience_cnt) * train_cfg.eval_every}"
                        f" epochs without improvement before stopping")
                if (patience_cnt
                        >= train_cfg.patience):
                    logger.info(
                        "Early stop @ ep%d  "
                        "best_val_loss=%.6f",
                        epoch + 1, best_loss)
                    stop_training = True
        elif do_val and epoch + 1 < selection_start_epoch:
            logger.info(
                "Warm-up epoch %d/%d: validation is report-only; "
                "checkpoint and patience are unchanged.",
                epoch + 1,
                selection_start_epoch - 1)


        current_metrics = dict(vm, weights_epoch=epoch + 1,
                               selection_metric=CHECKPOINT_SELECTION_METRIC,
                               metrics_scope='current_epoch')
        continuation = capture_state(rng, history, best_loss, best_mae,
                                     best_epoch, patience_cnt, contract)
        save_checkpoint(model, optimizer, scheduler, epoch + 1, current_metrics,
                        resume_path, model_cfg, train_cfg, 1, continuation)
        pd.DataFrame(history).to_csv(RESULT_DIR / 'training_history.csv', index=False)
        if stop_training:
            break

    if best_epoch < 1 or not math.isfinite(best_loss):
        raise RuntimeError("No finite post-warmup checkpoint was selected; training is not accepted")
    metrics_out = {
        "selection_metric": CHECKPOINT_SELECTION_METRIC,
        "selection_value": float(best_loss),
        "theta_true_used_for_selection": False,
        "selection_start_epoch": int(selection_start_epoch),
        "kl_warmup_epochs": int(train_cfg.kl_warmup_epochs),
        "val_rmse_h": next(row["val_rmse"] for row in history if row["epoch"] == best_epoch),
        "weights_epoch": int(best_epoch),
        "checkpoint": str(train_cfg.best_ckpt_path),
        "metrics_scope": "selected_best_epoch",
        "val_loss"    : float(best_loss),
        "val_mae_deg" : float(
            best_mae * 15.0),
        "val_mae_h"   : float(best_mae),
        "best_epoch"  : int(best_epoch),
        "lambda_atac" : float(
            train_cfg.lambda_atac),
        "lambda_rna"  : float(
            train_cfg.lambda_rna),
        "lambda_kl"   : float(
            train_cfg.lambda_kl),
        "lambda_reg"  : float(
            train_cfg.lambda_reg),
        "lambda_anch" : float(
            train_cfg.lambda_anch),
        "kappa_zt"    : float(
            train_cfg.kappa_zt),
        "phase_supervision_mode": phase_supervision["mode"],
        "effective_group_anchor_strength": float(
            phase_supervision["effective_group_anchor_strength"]),
        "lambda_cons" : float(
            train_cfg.lambda_cons),
        "lambda_unif" : float(
            train_cfg.lambda_unif),
        "modality_dropout": float(
            train_cfg.modality_dropout),
        "use_rna"     : train_cfg.use_rna,
        "use_atac"    : train_cfg.use_atac,
        "use_poe"     : train_cfg.use_poe,
        "n_train_cells": int(len(train_idx)),
        "n_val_cells": int(len(val_idx)),
        "n_trainable_parameters": int(
            count_parameters(model)),
        "val_rna_rmse": float(
            history[-1].get(
                "val_rna_rmse",
                float("nan"))
            if history
            else float("nan")),
        "val_atac_rmse": float(
            history[-1].get(
                "val_atac_rmse",
                float("nan"))
            if history
            else float("nan")),
        "val_rna_nll" : float(
            history[-1].get(
                "val_rna_nll",
                float("nan"))
            if history
            else float("nan")),
        "val_atac_nll": float(
            history[-1].get(
                "val_atac_nll",
                float("nan"))
            if history
            else float("nan")),
    }


    best_rows = [
        h for h in history
        if h.get("selection_eligible", False)
        and abs(h.get(
            "val_loss",
            float("inf"))
               - best_loss) < 1e-8]
    if best_rows:
        br = best_rows[0]
        metrics_out.update({
            "best_epoch"   : int(
                br["epoch"]),
            "val_rna_rmse" : float(
                br.get("val_rna_rmse",
                       float("nan"))),
            "val_atac_rmse": float(
                br.get("val_atac_rmse",
                       float("nan"))),
            "val_rna_nll"  : float(
                br.get("val_rna_nll",
                       float("nan"))),
            "val_atac_nll" : float(
                br.get("val_atac_nll",
                       float("nan"))),
        })

    metrics_json_path = os.path.join(
        train_cfg.result_dir,
        "metrics.json")
    with open(
            metrics_json_path,
            "w",
            encoding="utf-8") as f:
        json.dump(
            finite_json(metrics_out), f,
            indent=2, allow_nan=False)
    logger.info(
        "metrics.json → %s",
        metrics_json_path)


    hist_path = os.path.join(
        train_cfg.result_dir,
        "training_history.csv")
    pd.DataFrame(history).to_csv(
        hist_path, index=False)
    logger.info(
        "History → %s", hist_path)


    final_path = os.path.join(
        train_cfg.checkpoint_dir, "final_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(), "model_cfg": model_cfg,
        "train_cfg": train_cfg, "n_conditions": 1, "epoch": epoch + 1,
        "metrics": finite_json(dict(vm, weights_epoch=epoch + 1, metrics_scope="last_epoch")),
        "best_checkpoint": str(train_cfg.best_ckpt_path), "best_epoch": best_epoch,
    }, final_path)
    logger.info("Final model → %s", final_path)


    print("=" * 60)
    print("  Training complete")
    print(f"  use_rna    = {train_cfg.use_rna}")
    print(f"  use_atac   = {train_cfg.use_atac}")
    print(f"  use_poe    = {train_cfg.use_poe}")
    print(f"  Report-only MAE at selected epoch = "
          f"{best_mae:.4f}h"
          f"  ({best_mae*15:.2f}°)")
    print(f"  Selection metric = {CHECKPOINT_SELECTION_METRIC}")
    print(f"  Selection starts  = epoch {selection_start_epoch}")
    print(f"  Best loss  = "
          f"{best_loss:.4f}")
    print(f"  lambda_atac= "
          f"{train_cfg.lambda_atac:.2f}")
    print(f"  val_idx    → {val_idx_path}")
    print(f"  Best model → "
          f"{train_cfg.best_ckpt_path}")
    print(f"  Final model→ {final_path}")
    print(f"  History    → {hist_path}")
    print(f"  metrics    → "
          f"{metrics_json_path}")
    print("=" * 60)


def train(args):
    root_logger = logging.getLogger()
    existing_handlers = set(root_logger.handlers)
    try:
        return _train(args)
    finally:
        for handler in list(root_logger.handlers):
            if handler not in existing_handlers:
                root_logger.removeHandler(handler)
                handler.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=(
            "ClockVAE training "
            "from the registered configuration"))
    p.add_argument(
        "--data_dir",
        required=True,
        help="Data directory override")
    p.add_argument(
        "--data_mode",
        default="synthetic",
        choices=["synthetic", "real"],
        help="Input contract: synthetic or real")
    p.add_argument(
        "--real_h5ad",
        default=None,
        help="Processed real-data H5AD; defaults to the registered name in data_dir")
    p.add_argument(
        "--run_dir",
        required=True,
        help=(
            "Unique run directory containing "
            "checkpoints, logs and figures"))
    p.add_argument(
        "--species",
        default="mouse",
        choices=["mouse", "human"])
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume the same schedule from last_checkpoint.pt; legacy inference checkpoints are rejected")
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for training, data splitting and modality dropout")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--rna-only", action="store_true",
        help="Train from RNA without ATAC or cross-modality losses; sample-ZT supervision is unchanged",
    )
    p.add_argument("--epochs", type=int, help="Override the maximum training epochs")
    p.add_argument("--batch-size", type=int, help="Override the training batch size")
    p.add_argument("--hidden-dims", type=int, nargs="+", help="Override encoder layer widths")
    p.add_argument("--kl-warmup-epochs", type=int, help="Override KL warm-up duration")
    p.add_argument(
        "--lambda_reg",
        type=float,
        default=None,
        help=(
            "Per-cell sample-ZT regression weight; set to zero when collection time is not single-cell phase "
            "truth"))
    p.add_argument(
        "--lambda_anch",
        type=float,
        default=None,
        help="Sample-ZT group-mean anchoring weight")
    p.add_argument(
        "--kappa_zt",
        type=float,
        default=None,
        help="Sample-ZT group anchoring concentration; zero disables this term")
    p.add_argument(
        "--allow_per_cell_sample_zt",
        action="store_true",
        help=(
            "Explicitly authorize per-cell sample-ZT fitting in real data; use only for "
            "a justified single-cell phase supervision design"))
    return p.parse_args(argv)


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
