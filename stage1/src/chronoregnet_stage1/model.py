from __future__ import annotations
import math
from typing import Optional
import torch
import torch.nn as nn

from .config import (
    ModelConfig, TrainConfig,
    SPECIES_CONFIG)
from .encoders import (
    RNAEncoder, ATACEncoder)
from .poe import (
    ProductOfExperts,
    sample_von_mises)
from .decoders import (
    RNADecoder, ATACDecoder)
from .phase_predictor import PhasePredictor
from .losses import (
    compute_loss, get_kl_weight)


class ClockVAE(nn.Module):
    """Metadata-conditioned circular VAE with PoE, concatenation or one modality.

    Training uses Gaussian approximate phase sampling. Prediction returns the
    posterior mean to the phase head and decoders. Concentration describes the
    latent posterior; it is not a calibrated error bar for predicted clock time."""

    def __init__(
            self,
            model_cfg:    ModelConfig,
            n_conditions: int  = 1,
            use_rna:      bool = True,
            use_atac:     bool = True,
            use_poe:      bool = True,
    ) -> None:
        super().__init__()
        self.model_cfg    = model_cfg
        self.n_conditions = n_conditions


        self.use_rna  = use_rna
        self.use_atac = use_atac
        self.use_poe  = use_poe


        if not use_rna and not use_atac:
            raise ValueError(
                "At least one of use_rna and use_atac must be True")
        if use_poe and not (use_rna and use_atac):
            raise ValueError(
                "use_poe=True requires both "
                "use_rna=True and use_atac=True")


        rdim = model_cfg.rna_dim
        gdim = model_cfg.ga_dim
        h    = model_cfg.hidden_dims
        hd   = model_cfg.decoder_hidden_dims
        nct  = model_cfg.n_celltypes
        ce   = model_cfg.ct_embed_dim
        co   = model_cfg.cond_embed_dim
        dp   = model_cfg.dropout

        n_cond = (n_conditions
                  if n_conditions > 1
                  else None)


        self.rna_encoder = (
            RNAEncoder(
                rdim, h, nct,
                n_cond, ce, co, dp)
            if use_rna else None)

        self.atac_encoder = (
            ATACEncoder(
                gdim, h, nct,
                n_cond, ce, co, dp)
            if use_atac else None)


        self.poe = (
            ProductOfExperts()
            if use_poe else None)


        self.concat_fusion = (
            nn.Sequential(
                nn.Linear(4, 64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 2))
            if (use_rna and use_atac
                and not use_poe)
            else None)


        self.rna_decoder = (
            RNADecoder(
                rdim, hd, nct,
                n_cond, ce, co, dp)
            if use_rna else None)

        self.atac_decoder = (
            ATACDecoder(
                gdim, hd, nct,
                n_cond, ce, co, dp)
            if use_atac else None)


        self.phase_predictor = PhasePredictor(
            hidden_dims=[128, 64],
            dropout=0.05)


        peak_hours   = model_cfg.anchor_peak_hours
        anchor_genes = model_cfg.anchor_genes
        peak_rad = torch.tensor(
            [peak_hours[g] * 2 * math.pi / 24.0
             for g in anchor_genes],
            dtype=torch.float32)
        self.register_buffer("peak_phases", peak_rad)

        na = model_cfg.n_marker
        self.register_buffer(
            "anchor_idx",
            torch.arange(na, dtype=torch.long))


    def forward(
            self,
            x_rna:      torch.Tensor,
            x_atac:     torch.Tensor,
            ct_label:   torch.Tensor,
            cond_label: Optional[torch.Tensor],
            use_atac:   bool = True,
    ) -> dict:
        """Return posterior parameters, latent phase, reconstructions and predicted phase.

        Feature arrays have shape (batch, features); labels have shape (batch,).
        Angles and log concentrations have shape (batch, 1). The use_atac flag
        controls training-time ATAC dropout when an RNA encoder is available."""

        if not self.use_rna:
            use_atac = True
        if not self.use_atac:
            use_atac = False

        out: dict = {}


        if self.rna_encoder is not None:
            mu_r, lk_r = self.rna_encoder(
                x_rna, ct_label, cond_label)
            out["mu_rna"]        = mu_r
            out["log_kappa_rna"] = lk_r
        else:
            mu_r, lk_r = None, None


        _do_atac = (
            self.atac_encoder is not None
            and use_atac)
        if _do_atac:
            mu_a, lk_a = self.atac_encoder(
                x_atac, ct_label, cond_label)
            out["mu_atac"]        = mu_a
            out["log_kappa_atac"] = lk_a
        else:
            mu_a, lk_a = None, None


        if self.poe is not None:
            if mu_a is not None:
                mu_j, lk_j = self.poe(
                    mu_r, lk_r, mu_a, lk_a)
            else:
                mu_j, lk_j = self.poe(mu_r, lk_r)

        elif self.concat_fusion is not None:
            if mu_a is not None:
                feat  = torch.cat(
                    [mu_r, lk_r, mu_a, lk_a], dim=-1)
                fused = self.concat_fusion(feat)
                mu_j  = fused[:, :1]
                lk_j  = fused[:, 1:]
            else:
                mu_j, lk_j = mu_r, lk_r

        elif mu_r is not None:
            mu_j, lk_j = mu_r, lk_r
        else:
            mu_j, lk_j = mu_a, lk_a

        out["mu_joint"]        = mu_j
        out["log_kappa_joint"] = lk_j


        z_phase = sample_von_mises(
            mu_j, lk_j, training=self.training)
        out["z_phase"] = z_phase


        if self.rna_decoder is not None:
            out["x_rna_hat"] = self.rna_decoder(
                z_phase, ct_label, cond_label)
        else:
            out["x_rna_hat"] = torch.zeros_like(x_rna)

        if self.atac_decoder is not None:
            out["x_atac_hat"] = self.atac_decoder(
                z_phase, ct_label, cond_label)
        else:
            out["x_atac_hat"] = torch.zeros_like(x_atac)


        out["theta_hat"] = self.phase_predictor(
            z_phase, lk_j)

        return out


    @torch.no_grad()
    def predict_phase(
            self,
            x_rna:      torch.Tensor,
            x_atac:     Optional[torch.Tensor],
            ct_label:   torch.Tensor,
            cond_label: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return predicted phase in radians with shape (batch, 1); set eval mode."""
        self.eval()
        x_rna, x_atac, use_atac = self._prepare_inputs(
            x_rna, x_atac)
        out = self.forward(
            x_rna, x_atac, ct_label, cond_label,
            use_atac=use_atac)
        return out["theta_hat"]

    @torch.no_grad()
    def predict_full(
            self,
            x_rna:      torch.Tensor,
            x_atac:     Optional[torch.Tensor],
            ct_label:   torch.Tensor,
            cond_label: Optional[torch.Tensor] = None,
    ) -> dict:
        """Return deterministic inference outputs and latent concentration; set eval mode.

        ATAC may be omitted only when an RNA encoder is available. Returned
        kappa is exp(log_kappa_joint), not predictive-error calibration."""
        self.eval()
        x_rna, x_atac, use_atac = self._prepare_inputs(
            x_rna, x_atac)
        out = self.forward(
            x_rna, x_atac, ct_label, cond_label,
            use_atac=use_atac)


        out["kappa"] = torch.exp(out["log_kappa_joint"])
        return out


    def compute_loss(
            self,
            batch:            dict,
            train_cfg:        TrainConfig,
            epoch:            int,
            use_atac:         bool = True,
            use_weighted_mse: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """Compute the configured training objective from one collated batch."""
        device = next(self.parameters()).device

        x_rna  = batch["x_rna"].to(device)
        x_atac = batch["x_atac"].to(device)
        ct     = batch["cell_type_id"].to(device)
        cond   = batch["condition_id"].to(device)
        szt    = batch["sample_zt"].to(device)

        _use_atac = use_atac and self.use_atac

        out = self.forward(
            x_rna, x_atac, ct, cond,
            use_atac=_use_atac)

        kl_w = get_kl_weight(
            epoch,
            train_cfg.kl_warmup_epochs,
            train_cfg.kl_warmup_type)

        lambda_clock = getattr(
            train_cfg, "lambda_clock", 0.0)
        anchor_idx  = (self.anchor_idx
                       if lambda_clock > 0 else None)
        peak_phases = (self.peak_phases
                       if lambda_clock > 0 else None)

        mu_atac_for_loss = out.get(
            "mu_atac",
            out["mu_rna"]
            if "mu_rna" in out
            else out["mu_joint"])

        return compute_loss(
            x_rna_hat        = out["x_rna_hat"],
            x_atac_hat       = out["x_atac_hat"],
            theta_hat        = out["theta_hat"],
            mu_rna           = out.get(
                "mu_rna", out["mu_joint"]),
            mu_atac          = mu_atac_for_loss,
            log_kappa_joint  = out["log_kappa_joint"],
            x_rna_true       = x_rna,
            x_atac_true      = x_atac,
            sample_zt        = szt,
            cfg              = train_cfg,
            kl_weight        = kl_w,
            both_modalities  = _use_atac,
            anchor_idx       = anchor_idx,
            peak_phases      = peak_phases,
            use_weighted_mse = use_weighted_mse,
        )


    def _prepare_inputs(
            self,
            x_rna:  torch.Tensor,
            x_atac: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Prepare an unused ATAC placeholder when the RNA branch is sufficient."""
        if x_atac is None and not self.use_rna:
            raise ValueError("ATAC input is required for an ATAC-only model")
        use_atac = (
            x_atac is not None
            and self.use_atac)
        if not use_atac:
            x_atac = torch.zeros(
                x_rna.shape[0],
                self.model_cfg.ga_dim,
                dtype=x_rna.dtype,
                device=x_rna.device)
        return x_rna, x_atac, use_atac


    @classmethod
    def from_train_config(
            cls,
            model_cfg:    ModelConfig,
            train_cfg:    TrainConfig,
            n_conditions: int = 1,
    ) -> "ClockVAE":
        """Construct the model using the recorded modality and fusion switches."""
        return cls(
            model_cfg    = model_cfg,
            n_conditions = n_conditions,
            use_rna      = getattr(
                train_cfg, "use_rna", True),
            use_atac     = getattr(
                train_cfg, "use_atac", True),
            use_poe      = getattr(
                train_cfg, "use_poe", True),
        )

    def modality_info(self) -> dict:
        """Return modality metadata for logs and checkpoints."""
        return {
            "use_rna"    : self.use_rna,
            "use_atac"   : self.use_atac,
            "use_poe"    : self.use_poe,
            "fusion_mode": (
                "poe"
                if self.use_poe
                else (
                    "concat"
                    if self.concat_fusion is not None
                    else "single")),
            "has_rna_enc" : self.rna_encoder  is not None,
            "has_atac_enc": self.atac_encoder is not None,
            "has_rna_dec" : self.rna_decoder  is not None,
            "has_atac_dec": self.atac_decoder is not None,
        }

    def __repr__(self) -> str:
        info = self.modality_info()
        sp   = self.model_cfg.species
        rdim = self.model_cfg.rna_dim
        gdim = self.model_cfg.ga_dim
        nct  = self.model_cfg.n_celltypes
        return (
            f"ClockVAE("
            f"species={sp}, "
            f"rna_dim={rdim}, "
            f"ga_dim={gdim}, "
            f"n_ct={nct}, "
            f"use_rna={info['use_rna']}, "
            f"use_atac={info['use_atac']}, "
            f"fusion={info['fusion_mode']}"
            f")")
