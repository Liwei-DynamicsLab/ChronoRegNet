"""ClockVAE decoders, with architecture inspired by TemporalVAE.

Sine/cosine features preserve phase periodicity in evaluation mode. The
Softplus output is nonnegative; centered input targets require separate
scientific review rather than an undocumented output-activation change."""

from __future__ import annotations
from typing import List, Optional

import torch
import torch.nn as nn


def _build_mlp(dims:    List[int],
               dropout: float) -> nn.Sequential:
    """Build Linear, LayerNorm, GELU and Dropout blocks for the specified widths."""
    layers = []
    for i in range(len(dims) - 1):
        layers += [
            nn.Linear(dims[i], dims[i + 1]),
            nn.LayerNorm(dims[i + 1]),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
    return nn.Sequential(*layers)


class _BaseDecoder(nn.Module):
    """Reconstruct nonnegative features from phase and metadata embeddings."""

    def __init__(self,
                 output_dim:     int,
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


        mlp_in = 2 + ct_embed_dim + cond_dim
        self.backbone = _build_mlp(
            [mlp_in] + hidden_dims, dropout
        )


        self.recon_head = nn.Linear(hidden_dims[-1], output_dim)
        nn.init.xavier_uniform_(self.recon_head.weight)
        nn.init.zeros_(self.recon_head.bias)

    def forward(
            self,
            z_phase:    torch.Tensor,
            ct_label:   torch.Tensor,
            cond_label: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode phase (batch, 1) to features (batch, output_dim).

        Condition labels are required when a condition embedding is configured."""

        if self.use_cond and cond_label is None:
            raise ValueError("cond_label is required for a condition-aware decoder")
        phase_feat = torch.cat([torch.cos(z_phase),
                                 torch.sin(z_phase)], dim=-1)  # [batch, 2]

        feats = [phase_feat, self.ct_embed(ct_label)]
        if self.use_cond and cond_label is not None:
            feats.append(self.cond_embed(cond_label))

        h     = self.backbone(torch.cat(feats, dim=-1))
        recon = self.recon_head(h)


        return torch.nn.functional.softplus(recon)


class RNADecoder(_BaseDecoder):
    """Return RNA reconstructions with shape (batch, rna_dim)."""

    def __init__(self,
                 rna_dim:        int,
                 hidden_dims:    List[int],
                 n_celltypes:    int,
                 n_conditions:   Optional[int] = None,
                 ct_embed_dim:   int   = 16,
                 cond_embed_dim: int   = 8,
                 dropout:        float = 0.1) -> None:
        super().__init__(
            output_dim     = rna_dim,
            hidden_dims    = hidden_dims,
            n_celltypes    = n_celltypes,
            n_conditions   = n_conditions,
            ct_embed_dim   = ct_embed_dim,
            cond_embed_dim = cond_embed_dim,
            dropout        = dropout,
        )


class ATACDecoder(_BaseDecoder):
    """Return gene-activity reconstructions with shape (batch, ga_dim)."""

    def __init__(self,
                 ga_dim:         int,
                 hidden_dims:    List[int],
                 n_celltypes:    int,
                 n_conditions:   Optional[int] = None,
                 ct_embed_dim:   int   = 16,
                 cond_embed_dim: int   = 8,
                 dropout:        float = 0.1) -> None:
        super().__init__(
            output_dim     = ga_dim,
            hidden_dims    = hidden_dims,
            n_celltypes    = n_celltypes,
            n_conditions   = n_conditions,
            ct_embed_dim   = ct_embed_dim,
            cond_embed_dim = cond_embed_dim,
            dropout        = dropout,
        )


if __name__ == "__main__":
    import math

    B, rna_d, ga_d = 32, 2000, 2000
    hidden = [128, 256, 512, 1024]
    n_ct, n_cond = 4, 2

    rna_dec  = RNADecoder(rna_d,  hidden, n_ct, n_cond)
    atac_dec = ATACDecoder(ga_d,  hidden, n_ct, n_cond)
    rna_dec.eval()
    atac_dec.eval()

    z    = torch.randn(B, 1)
    ct   = torch.randint(0, n_ct,   (B,))
    cond = torch.randint(0, n_cond, (B,))

    x_rna_recon  = rna_dec(z,  ct, cond)
    x_atac_recon = atac_dec(z, ct, cond)


    assert x_rna_recon.shape  == (B, rna_d)
    assert x_atac_recon.shape == (B, ga_d)


    assert x_rna_recon.min()  > 0
    assert x_atac_recon.min() > 0


    z_shift = z + 2 * math.pi
    assert torch.allclose(
        rna_dec(z, ct, cond),
        rna_dec(z_shift, ct, cond),
        atol=1e-5
    )
    assert torch.allclose(
        atac_dec(z, ct, cond),
        atac_dec(z_shift, ct, cond),
        atol=1e-5
    )


    rna_dec_no_cond = RNADecoder(rna_d, hidden, n_ct,
                                  n_conditions=None)
    out_no_cond = rna_dec_no_cond(z, ct, cond_label=None)
    assert out_no_cond.shape == (B, rna_d)


    z2 = torch.randn(B, 1, requires_grad=True)
    rna_dec(z2, ct, cond).sum().backward()
    assert z2.grad is not None

    print("decoders: self-checks passed")
