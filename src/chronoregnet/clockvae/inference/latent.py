"""Restore trusted ClockVAE checkpoints and export deterministic per-cell predictions.

Legacy z_phase is an alias of theta_hat. The two-column mu is the joint
posterior mean mapped to a circle, not an encoder-state UMAP."""
from __future__ import annotations

import logging
import numpy as np
import torch
from pathlib import Path
from typing import Callable, Optional, Dict

logger = logging.getLogger(__name__)


def _restore_anchor_buffers(model, state_dict, train_cfg):
    """Restore data-defined buffers without relaxing learned-parameter checks."""
    for name in ("anchor_idx", "peak_phases"):
        value = state_dict.get(name)
        if not isinstance(value, torch.Tensor) or value.ndim != 1 or value.layout != torch.strided:
            raise ValueError(f"Checkpoint {name} must be a one-dimensional dense tensor")
    indices, phases = state_dict["anchor_idx"], state_dict["peak_phases"]
    if indices.dtype != torch.long:
        raise ValueError("Checkpoint anchor_idx must contain int64 feature indices")
    if (torch.any(indices < 0) or torch.any(indices >= model.model_cfg.rna_dim)
            or indices.unique().numel() != indices.numel()):
        raise ValueError("Checkpoint anchor_idx must contain unique in-range RNA feature indices")
    if not phases.is_floating_point() or not torch.isfinite(phases).all():
        raise ValueError("Checkpoint peak_phases must contain finite floating-point angles")
    if phases.numel() not in (0, indices.numel()):
        raise ValueError("Checkpoint peak_phases must be empty or align with anchor_idx")
    if getattr(train_cfg, "lambda_clock", 0.0) > 0 and not phases.numel():
        raise ValueError("An active clock-gene loss requires nonempty checkpoint peak_phases")

    # Historical benchmarks selected markers dynamically without serializing the
    # process-wide species table. The saved buffers, not today's defaults, define
    # those markers; inference never changes that global table.
    for name in ("anchor_idx", "peak_phases"):
        model.register_buffer(name, torch.empty_like(state_dict[name], device=model.anchor_idx.device))


def load_model(
    ckpt_path : str,
    device    : Optional[str] = None,
):
    """Restore recorded modality switches and conditions from a trusted local checkpoint.

    Historical checkpoints contain pickled configuration objects. Never load
    an untrusted checkpoint; verify its registered SHA-256 before use."""
    from ..model import ClockVAE
    from ..config import ModelConfig, TrainConfig
    from .. import checkpoint_pickle

    device = torch.device(
        device if device
        else ("cuda"
              if torch.cuda.is_available()
              else "cpu"))

    ckpt = torch.load(
        ckpt_path,
        map_location  = "cpu",
        weights_only  = False,
        pickle_module = checkpoint_pickle)


    for key in ("model_cfg", "config",
                "model_config"):
        if key in ckpt:
            cfg_obj = ckpt[key]
            break
    else:
        raise KeyError(
            f"Checkpoint lacks model configuration, "
            f"available keys: {list(ckpt.keys())}")

    if isinstance(cfg_obj, ModelConfig):
        cfg      = cfg_obj
        cfg_dict = cfg.__dict__
    elif isinstance(cfg_obj, dict):
        cfg_dict = cfg_obj
        cfg      = ModelConfig(**cfg_dict)
    else:
        raise TypeError(
            f"Unsupported config type: {type(cfg_obj)}")

    if "train_cfg" not in ckpt:
        raise ValueError("Checkpoint lacks train_cfg; modality architecture cannot be verified")
    train_cfg = ckpt["train_cfg"]
    if isinstance(train_cfg, dict):
        train_cfg = TrainConfig(**train_cfg)
    model = ClockVAE.from_train_config(
        model_cfg=cfg, train_cfg=train_cfg,
        n_conditions=int(ckpt.get("n_conditions", 1)),
    ).to(device)


    for key in ("model_state_dict", "state_dict"):
        if key in ckpt:
            state_dict = ckpt[key]
            break
    else:
        raise KeyError(
            f"Checkpoint lacks model weights, "
            f"available keys: {list(ckpt.keys())}")

    _restore_anchor_buffers(model, state_dict, train_cfg)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    logger.info(
        "Model loaded: %s | epoch=%s | device=%s",
        ckpt_path,
        ckpt.get("epoch", "unknown"),
        device)

    return model, cfg_dict, device


def _extract_keys(
        out: dict | tuple,
) -> tuple:
    """Extract predicted angle, posterior mean and log concentration from supported output keys."""
    if isinstance(out, dict):

        z_phase = out.get(
            "theta_hat",
            out.get("z_phase",
            out.get("z", None)))


        mu = out.get(
            "mu_joint",
            out.get("mu_rna",
            out.get("mu",
            out.get("mu_phase", None))))


        log_kappa = out.get(
            "log_kappa_joint",
            out.get("log_kappa",
            out.get("log_k", None)))

        if z_phase is None:
            raise KeyError(
                f"[latent.py] Missing predicted phase "
                f"(theta_hat/z_phase/z), "
                f"available model output keys: {list(out.keys())}")
        if mu is None:
            raise KeyError(
                f"[latent.py] Missing posterior mean "
                f"(mu_joint/mu_rna/mu/mu_phase), "
                f"available model output keys: {list(out.keys())}")
        if log_kappa is None:
            raise KeyError(
                f"[latent.py] Missing log concentration "
                f"(log_kappa_joint/log_kappa/log_k), "
                f"available model output keys: {list(out.keys())}")

    else:
        z_phase   = out[0]
        mu        = out[1]
        log_kappa = out[2]

    return z_phase, mu, log_kappa


def _extract_modality_mu(
        out: dict | tuple,
) -> tuple[object, object]:
    """Return optional scalar mean angles from the RNA and ATAC encoders."""
    if not isinstance(out, dict):
        return None, None

    mu_rna_t  = out.get("mu_rna",  None)
    mu_atac_t = out.get("mu_atac", None)
    return mu_rna_t, mu_atac_t


def infer_latent(
    model,
    x_rna     : np.ndarray,
    x_atac    : Optional[np.ndarray],
    ct_label  : np.ndarray,
    cond_label: Optional[np.ndarray] = None,
    batch_size: int                  = 512,
    device    : Optional[torch.device] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, np.ndarray]:
    """Predict phase and latent concentration in batches.

    pred_rad and z_phase contain theta_hat; mu_1d contains mu_joint, while
    mu contains its cosine/sine embedding. An absent modality mean is all
    NaN. Kappa is not calibrated uncertainty of the nonlinear phase head."""
    from ..data_loader import _finite_matrix, _integer_vector

    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    _finite_matrix(x_rna, "x_rna")
    if x_atac is not None:
        _finite_matrix(x_atac, "x_atac")
        if len(x_rna) != len(x_atac):
            raise ValueError("RNA and ATAC cell axes differ")
    elif not getattr(model, "use_rna", True):
        raise ValueError("This checkpoint requires ATAC input")
    ct_label = _integer_vector(ct_label, "ct_label", len(x_rna))
    if cond_label is None:
        if getattr(model, "n_conditions", 1) != 1:
            raise ValueError("Condition labels are required for multiple conditions")
        cond_label = np.zeros(len(x_rna), dtype=np.int64)
    cond_label = _integer_vector(cond_label, "cond_label", len(x_rna))
    if device is None:
        device = next(model.parameters()).device

    use_atac = getattr(model, "use_atac", True) and x_atac is not None

    N = len(x_rna)
    z_list       = []
    mu_list      = []
    lk_list      = []
    mu_rna_list  = []
    mu_atac_list = []

    model.eval()
    with torch.no_grad():
        total_batches = int(np.ceil(N / batch_size))
        for batch_position, start in enumerate(range(0, N, batch_size), start=1):
            end = min(start + batch_size, N)

            xr_b = torch.tensor(
                x_rna[start:end],
                dtype=torch.float32).to(device)
            xa_b = (torch.tensor(
                x_atac[start:end],
                dtype=torch.float32).to(device) if use_atac
                else torch.empty((end - start, 0), dtype=torch.float32, device=device))
            ct_b = torch.tensor(
                ct_label[start:end],
                dtype=torch.long).to(device)
            cond_b = (
                torch.tensor(
                    cond_label[start:end],
                    dtype=torch.long).to(device)
                if cond_label is not None
                else None)

            out = model(
                xr_b, xa_b, ct_b, cond_b,
                use_atac=use_atac,
            )


            z_phase, mu, log_kappa = _extract_keys(out)

            z_list .append(z_phase  .squeeze(-1).cpu().numpy())
            mu_list.append(mu       .squeeze(-1).cpu().numpy())
            lk_list.append(log_kappa.squeeze(-1).cpu().numpy())


            B = end - start
            mu_rna_t, mu_atac_t = _extract_modality_mu(out)

            mu_rna_list.append(
                mu_rna_t.squeeze(-1).cpu().numpy()
                if mu_rna_t is not None
                else np.full(B, np.nan, dtype=np.float32))

            mu_atac_list.append(
                mu_atac_t.squeeze(-1).cpu().numpy()
                if mu_atac_t is not None
                else np.full(B, np.nan, dtype=np.float32))
            if progress_callback is not None:
                progress_callback(batch_position, total_batches)


    z_phase_all   = np.concatenate(z_list)
    mu_1d_all     = np.concatenate(mu_list)
    log_kappa_all = np.concatenate(lk_list)       # (N,)
    kappa_all     = np.exp(log_kappa_all)         # (N,)
    mu_rna_all    = np.concatenate(mu_rna_list)   # (N,)
    mu_atac_all   = np.concatenate(mu_atac_list)  # (N,)

    for name, values in (("pred_rad", z_phase_all), ("mu", mu_1d_all),
                         ("log_kappa", log_kappa_all), ("kappa", kappa_all)):
        if values.shape != (N,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid model output: {name}")

    # Convert the predicted clock angle, not the joint posterior mean.

    pred_h = (
        np.mod(z_phase_all, 2.0 * np.pi)
        / (2.0 * np.pi) * 24.0
    )


    mu_2d_all = np.stack(
        [np.cos(mu_1d_all), np.sin(mu_1d_all)],
        axis=1,
    ).astype(np.float32)   # (N, 2)

    logger.info(
        "Inference complete: n=%d | pred_h [%.2f, %.2f] | kappa mean=%.3f",
        N, pred_h.min(), pred_h.max(), kappa_all.mean(),
    )
    logger.info(
        "mu circular embedding: shape=%s | "
        "cos range=[%.4f, %.4f] | sin range=[%.4f, %.4f]",
        mu_2d_all.shape,
        mu_2d_all[:, 0].min(), mu_2d_all[:, 0].max(),
        mu_2d_all[:, 1].min(), mu_2d_all[:, 1].max(),
    )

    return {

        "z_phase"  : z_phase_all.astype(np.float32),
        "mu"       : mu_2d_all,            # (N, 2) ← Fix v3
        "mu_1d"    : mu_1d_all.astype(np.float32),
        "log_kappa": log_kappa_all.astype(np.float32),
        "kappa"    : kappa_all.astype(np.float32),
        "pred_rad" : z_phase_all.astype(np.float32),
        "pred_h"   : pred_h.astype(np.float32),

        "mu_rna"   : mu_rna_all.astype(np.float32),
        "mu_atac"  : mu_atac_all.astype(np.float32),
    }
