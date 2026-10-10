from __future__ import annotations
import math
import torch
import torch.nn.functional as F

from .phase_predictor import circular_mean, zt_to_rad
from .config import TrainConfig


def recon_loss(x_hat: torch.Tensor,
               x_true: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(x_hat, x_true)


def weighted_mse_log1p(
        pred:           torch.Tensor,
        target:         torch.Tensor,
        nonzero_weight: float = 5.0,
        eps:            float = 1e-8,
) -> torch.Tensor:
    """Sum weighted mean squared errors on positive and nonpositive targets.

    For nonnegative log1p targets these are detected and zero entries.
    Centered real-data targets do not have that detection interpretation."""
    err2   = (pred - target) ** 2
    mask   = (target > 0).float()
    mse_nz = (err2 * mask      ).sum() / (mask.sum()       + eps)
    mse_z  = (err2 * (1 - mask)).sum() / ((1 - mask).sum() + eps)
    return nonzero_weight * mse_nz + mse_z


def kl_von_mises_loss(
        log_kappa: torch.Tensor,
        free_bits: float = 0.3,
) -> torch.Tensor:
    """Compute von Mises KL to a uniform prior with a per-cell free-bits floor."""
    kappa  = torch.exp(log_kappa).clamp(1e-6, 1e4)


    i0e    = torch.special.i0e(kappa).clamp(min=1e-8)
    i1e    = torch.special.i1e(kappa)

    log_i0 = kappa + torch.log(i0e)  # log I₀(κ)
    A      = (i1e / i0e).clamp(0.0, 1.0 - 1e-6)   # I₁/I₀

    kl = (kappa * A - log_i0).clamp(min=0.0)


    if free_bits > 0.0:
        kl = torch.clamp(kl, min=free_bits)

    return kl.mean()


def direct_zt_loss(
        theta_hat: torch.Tensor,   # [B, 1]
        sample_zt: torch.Tensor,   # [B]
        period:    float = 24.0,
) -> torch.Tensor:
    """Penalize squared circular error to sample ZT for labels >= 0."""
    valid = sample_zt >= 0.0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=theta_hat.device)

    theta_v  = theta_hat.squeeze(-1)[valid]
    zt_rad   = zt_to_rad(sample_zt[valid], period)
    diff     = torch.atan2(
        torch.sin(theta_v - zt_rad),
        torch.cos(theta_v - zt_rad))
    return (diff ** 2).mean()

def phase_anchor_loss(
        theta_hat: torch.Tensor,
        sample_zt: torch.Tensor,
        kappa_zt:  float = 0.8,
        period:    float = 24.0,
) -> torch.Tensor:
    """Average group-mean circular alignment over observed ZTs, scaled by kappa_zt."""
    valid = sample_zt >= 0.0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=theta_hat.device)

    theta_v  = theta_hat.squeeze(-1)[valid]
    zt_v     = sample_zt[valid]
    zt_rad   = zt_to_rad(zt_v, period)
    loss_sum = torch.tensor(0.0, device=theta_hat.device)
    n_groups = 0

    for zt_val in zt_v.unique():
        mask       = zt_v == zt_val
        circ_mu    = circular_mean(theta_v[mask])
        grp_zt_rad = zt_rad[mask][0]
        loss_sum = loss_sum + (-kappa_zt * torch.cos(circ_mu - grp_zt_rad))
        n_groups  += 1

    return loss_sum / max(n_groups, 1)


def modality_consistency_loss(
    mu_rna: torch.Tensor,    # [B, 1]
    mu_atac: torch.Tensor,   # [B, 1]
    theta_hat: torch.Tensor,
) -> torch.Tensor:
    """Align each modality mean with the predicted phase using circular cosine loss."""

    mu_rna = mu_rna.squeeze(-1)
    mu_atac = mu_atac.squeeze(-1)
    theta_hat = theta_hat.squeeze(-1)


    loss_rna = 1.0 - torch.cos(mu_rna - theta_hat)
    loss_atac = 1.0 - torch.cos(mu_atac - theta_hat)

    return (loss_rna + loss_atac).mean()


def phase_uniformity_loss(
        theta_hat: torch.Tensor,   # [B, 1]
) -> torch.Tensor:
    """Penalize the squared first circular resultant length.

    A zero first moment does not imply a uniform phase distribution."""
    theta    = theta_hat.squeeze(-1)
    mean_cos = torch.cos(theta).mean()
    mean_sin = torch.sin(theta).mean()
    return mean_cos ** 2 + mean_sin ** 2


def clock_gene_anchor_loss(
        theta_hat:   torch.Tensor,   # [B, 1]
        x_rna:       torch.Tensor,   # [B, G]
        anchor_idx:  torch.Tensor,   # [NA]
        peak_phases: torch.Tensor,   # [NA]
) -> torch.Tensor:
    """Align selected expression profiles with configured cosine peak phases."""
    x_anch   = x_rna[:, anchor_idx]
    cos_pred = torch.cos(
        theta_hat - peak_phases.unsqueeze(0))          # [B,1] - [1,NA] = [B,NA]

    x_c  = x_anch  - x_anch.mean(0,  keepdim=True)
    cp_c = cos_pred - cos_pred.mean(0, keepdim=True)

    var_x   = x_c.pow(2).mean(0)
    var_cos = cp_c.pow(2).mean(0)
    valid   = (var_x > 1e-4) & (var_cos > 1e-4)

    if valid.sum() == 0:
        return torch.zeros(1, device=x_rna.device).squeeze()

    num  = (x_c * cp_c).mean(0)
    den  = (var_x * var_cos).sqrt().clamp(min=1e-8)
    corr = num[valid] / den[valid]
    return torch.clamp(-corr, min=0.0).mean()


def get_kl_weight(
        epoch:         int,
        warmup_epochs: int,
        warmup_type:   str = "cosine",
) -> float:
    if warmup_type == "none" or warmup_epochs <= 0:
        return 1.0
    if epoch >= warmup_epochs:
        return 1.0
    t = epoch / warmup_epochs
    if warmup_type == "cosine":
        return float(0.5 * (1.0 - math.cos(math.pi * t)))
    return float(t)


def circular_mae_hours(
        pred_rad: torch.Tensor,
        true_rad: torch.Tensor,
) -> torch.Tensor:
    pred, true = pred_rad.squeeze(), true_rad.squeeze()
    valid = true > -0.5
    if valid.sum() == 0:
        return torch.tensor(0.0, device=pred_rad.device)
    diff = torch.atan2(
        torch.sin(pred[valid] - true[valid]),
        torch.cos(pred[valid] - true[valid]))
    return diff.abs().mean() / (2 * math.pi) * 24.0


def circular_rmse_hours(
        pred_rad: torch.Tensor,
        true_rad: torch.Tensor,
) -> torch.Tensor:
    pred, true = pred_rad.squeeze(), true_rad.squeeze()
    valid = true > -0.5
    if valid.sum() == 0:
        return torch.tensor(0.0, device=pred_rad.device)
    diff = torch.atan2(
        torch.sin(pred[valid] - true[valid]),
        torch.cos(pred[valid] - true[valid]))
    return diff.pow(2).mean().sqrt() / (2 * math.pi) * 24.0


def compute_loss(
        x_rna_hat:       torch.Tensor,
        x_atac_hat:      torch.Tensor,
        theta_hat:       torch.Tensor,
        mu_rna:          torch.Tensor,
        mu_atac:         torch.Tensor,
        log_kappa_joint: torch.Tensor,
        x_rna_true:      torch.Tensor,
        x_atac_true:     torch.Tensor,
        sample_zt:       torch.Tensor,
        cfg:             TrainConfig,
        kl_weight:       float = 1.0,
        both_modalities: bool  = True,
        anchor_idx:      torch.Tensor = None,
        peak_phases:     torch.Tensor = None,
        use_weighted_mse: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine reconstruction, circular KL, supervision and configured regularizers.

    Modality consistency uses the predicted phase. Clock-gene anchoring is
    active only when its weight, indices and peak phases are supplied."""

    if use_weighted_mse:
        l_rna  = weighted_mse_log1p(x_rna_hat,  x_rna_true)
        l_atac = weighted_mse_log1p(x_atac_hat, x_atac_true)
    else:
        l_rna  = recon_loss(x_rna_hat,  x_rna_true)
        l_atac = recon_loss(x_atac_hat, x_atac_true)


    free_bits = getattr(cfg, "kl_free_bits", 0.3)
    l_kl = kl_von_mises_loss(log_kappa_joint, free_bits=free_bits)


    lambda_reg = getattr(cfg, "lambda_reg", 0.0)
    l_reg = (direct_zt_loss(theta_hat, sample_zt)
             if lambda_reg > 0
             else torch.tensor(0.0, device=theta_hat.device))


    l_anchor = phase_anchor_loss(
        theta_hat, sample_zt, kappa_zt=cfg.kappa_zt)


    l_cons = (modality_consistency_loss(
                mu_rna, mu_atac, theta_hat)
            if both_modalities
            else torch.tensor(0.0,
                                device=theta_hat.device))


    l_unif = phase_uniformity_loss(theta_hat)


    lambda_clock = getattr(cfg, "lambda_clock", 0.0)
    l_clock = (
        clock_gene_anchor_loss(
            theta_hat, x_rna_true, anchor_idx, peak_phases)
        if lambda_clock > 0
           and anchor_idx is not None
           and peak_phases is not None
        else torch.tensor(0.0, device=theta_hat.device)
    )

    total = (
          cfg.lambda_rna  * l_rna
        + cfg.lambda_atac * l_atac
        + kl_weight * cfg.lambda_kl * l_kl
        + lambda_reg      * l_reg
        + cfg.lambda_anch * l_anchor
        + cfg.lambda_cons * l_cons
        + cfg.lambda_unif * l_unif
        + lambda_clock    * l_clock
    )

    terms = dict(
        total    = total.item(),
        l_rna    = l_rna.item(),
        l_atac   = l_atac.item(),
        l_kl     = l_kl.item(),
        l_reg    = l_reg.item(),
        l_anchor = l_anchor.item(),
        l_cons   = l_cons.item(),
        l_unif   = l_unif.item(),
        l_clock  = l_clock.item(),
        kl_weight = kl_weight,
    )

    return total, terms

def clockvae_loss(out: dict,
                  batch: dict,
                  cfg: TrainConfig,
                  kl_weight: float = 1.0):

    """Adapt ClockVAE outputs or legacy log_kappa outputs to the loss function."""
    log_kappa = (out["log_kappa_joint"] if "log_kappa_joint" in out
                 else out["log_kappa"])
    total, terms = compute_loss(
        x_rna_hat       = out["x_rna_hat"],
        x_atac_hat      = out["x_atac_hat"],
        theta_hat       = out["theta_hat"],
        mu_rna          = out.get("mu_rna", out.get("mu_joint")),
        mu_atac         = out.get("mu_atac", out.get("mu_joint")),
        log_kappa_joint = log_kappa,

        x_rna_true      = batch["x_rna"],
        x_atac_true     = batch["x_atac"],
        sample_zt       = batch["sample_zt"],

        cfg             = cfg,
        kl_weight       = kl_weight,
        both_modalities = "mu_rna" in out and "mu_atac" in out,
    )

    return total, terms
