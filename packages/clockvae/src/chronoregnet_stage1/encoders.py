"""ClockVAE modality encoders, with architecture inspired by TemporalVAE.

Each returns a mean direction and log concentration with shape (batch, 1).
Latent sampling and prediction heads are implemented by ClockVAE."""

from __future__ import annotations
import math
from typing import List, Optional

import torch
import torch.nn as nn

from .config import LOG_KAPPA_MAX


def _build_mlp(in_dim:      int,
               hidden_dims: List[int],
               dropout:     float) -> nn.Sequential:
    """Apply Linear, LayerNorm, GELU and Dropout at every hidden layer."""
    layers = []
    prev   = in_dim
    for h in hidden_dims:
        layers += [
            nn.Linear(prev, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
        prev = h
    return nn.Sequential(*layers)


class _ModalityEncoder(nn.Module):
    """Encode processed features with cell-type and optional condition embeddings."""

    def __init__(self,
                 input_dim:      int,
                 hidden_dims:    List[int],
                 n_celltypes:    int,
                 n_conditions:   Optional[int] = None,
                 ct_embed_dim:   int   = 16,
                 cond_embed_dim: int   = 8,
                 dropout:        float = 0.1) -> None:
        super().__init__()


        self.ct_embed = nn.Embedding(n_celltypes, ct_embed_dim)

        self.use_cond = (n_conditions is not None
                         and n_conditions > 0)
        if self.use_cond:
            self.cond_embed = nn.Embedding(n_conditions,
                                           cond_embed_dim)
            cond_dim = cond_embed_dim
        else:
            self.cond_embed = None
            cond_dim        = 0


        mlp_in         = input_dim + ct_embed_dim + cond_dim
        self.backbone  = _build_mlp(mlp_in, hidden_dims, dropout)
        feat_dim       = hidden_dims[-1]


        self.mu_head        = nn.Linear(feat_dim, 2)
        self.log_kappa_head = nn.Linear(feat_dim, 1)


        nn.init.xavier_uniform_(self.mu_head.weight)
        nn.init.zeros_(self.mu_head.bias)

        nn.init.zeros_(self.log_kappa_head.bias)

    def forward(
            self,
            x:          torch.Tensor,
            ct_label:   torch.Tensor,
            cond_label: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean direction in radians and log concentration in [-4, LOG_KAPPA_MAX].

        Condition labels are required when a condition embedding is configured."""
        if self.use_cond and cond_label is None:
            raise ValueError("cond_label is required for a condition-aware encoder")
        feats = [x, self.ct_embed(ct_label)]
        if self.use_cond and cond_label is not None:
            feats.append(self.cond_embed(cond_label))

        h = self.backbone(torch.cat(feats, dim=-1))   # [batch, feat_dim]


        mu_vec    = self.mu_head(h)                           # [batch, 2]
        mu        = torch.atan2(mu_vec[:, 1:2], mu_vec[:, 0:1])  # [batch, 1] ∈(-π,π]
        log_kappa = self.log_kappa_head(h).clamp(-4.0, LOG_KAPPA_MAX)

        return mu, log_kappa


class RNAEncoder(_ModalityEncoder):
    """Encode the RNA feature matrix with shape (batch, rna_dim)."""

    def __init__(self,
                 rna_dim:        int,
                 hidden_dims:    List[int],
                 n_celltypes:    int,
                 n_conditions:   Optional[int] = None,
                 ct_embed_dim:   int   = 16,
                 cond_embed_dim: int   = 8,
                 dropout:        float = 0.1) -> None:
        super().__init__(
            input_dim      = rna_dim,
            hidden_dims    = hidden_dims,
            n_celltypes    = n_celltypes,
            n_conditions   = n_conditions,
            ct_embed_dim   = ct_embed_dim,
            cond_embed_dim = cond_embed_dim,
            dropout        = dropout,
        )


class ATACEncoder(_ModalityEncoder):
    """Encode the gene-activity matrix with shape (batch, ga_dim)."""

    def __init__(self,
                 ga_dim:         int,
                 hidden_dims:    List[int],
                 n_celltypes:    int,
                 n_conditions:   Optional[int] = None,
                 ct_embed_dim:   int   = 16,
                 cond_embed_dim: int   = 8,
                 dropout:        float = 0.1) -> None:
        super().__init__(
            input_dim      = ga_dim,
            hidden_dims    = hidden_dims,
            n_celltypes    = n_celltypes,
            n_conditions   = n_conditions,
            ct_embed_dim   = ct_embed_dim,
            cond_embed_dim = cond_embed_dim,
            dropout        = dropout,
        )


if __name__ == "__main__":
    B, rna_d, ga_d = 32, 2000, 2000
    hidden = [1024, 512, 256, 128]
    n_ct, n_cond = 4, 2

    rna_enc  = RNAEncoder(rna_d,  hidden, n_ct, n_cond)
    atac_enc = ATACEncoder(ga_d,  hidden, n_ct, n_cond)

    x_rna   = torch.rand(B, rna_d)
    x_atac  = torch.rand(B, ga_d)
    ct      = torch.randint(0, n_ct,  (B,))
    cond    = torch.randint(0, n_cond,(B,))

    mu_r, lk_r = rna_enc(x_rna,  ct, cond)
    mu_a, lk_a = atac_enc(x_atac, ct, cond)


    assert mu_r.shape  == (B, 1)
    assert lk_r.shape  == (B, 1)
    assert mu_a.shape  == (B, 1)
    assert lk_a.shape  == (B, 1)


    assert mu_r.abs().max()  <= math.pi + 1e-4
    assert mu_a.abs().max()  <= math.pi + 1e-4
    assert lk_r.max()        <= LOG_KAPPA_MAX + 1e-4
    assert lk_a.max()        <= LOG_KAPPA_MAX + 1e-4
    assert lk_r.min()        >= -4.0 - 1e-4


    (mu_r.sum() + lk_r.sum()).backward()
    for p in rna_enc.parameters():
        assert p.grad is not None

    print("encoders: self-checks passed")
