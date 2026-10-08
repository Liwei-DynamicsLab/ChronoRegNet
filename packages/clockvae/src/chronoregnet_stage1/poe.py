"""Gated circular product of experts and approximate phase sampling."""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn

from .config import LOG_KAPPA_MAX, KAPPA_MAX


class ProductOfExperts(nn.Module):
    """Combine natural-parameter vectors with a detached ATAC gate.

    RNA has unit weight. ATAC is weighted by sigmoid(log_kappa_a-log_kappa_r).
    The prior_kappa argument is retained for compatibility and is unused;
    the loss implements regularization against a uniform circular prior."""

    def __init__(self, prior_kappa: float = 0.0) -> None:
        super().__init__()
        self.prior_kappa = prior_kappa

    def forward(
            self,
            mu_r:        torch.Tensor,            # [batch, 1]
            log_kappa_r: torch.Tensor,            # [batch, 1]
            mu_a:        Optional[torch.Tensor] = None,   # [batch, 1]
            log_kappa_a: Optional[torch.Tensor] = None,  # [batch, 1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse (batch, 1) expert parameters; ATAC parameters must both be present or absent."""
        if (mu_a is None) != (log_kappa_a is None):
            raise ValueError("mu_a and log_kappa_a must both be provided or both be None")
        eps = 1e-8


        kappa_r = torch.exp(log_kappa_r).clamp(max=KAPPA_MAX)
        C = kappa_r * torch.cos(mu_r)    # [batch, 1]
        S = kappa_r * torch.sin(mu_r)    # [batch, 1]


        if mu_a is not None and log_kappa_a is not None:
            kappa_a = torch.exp(log_kappa_a).clamp(max=KAPPA_MAX)


            delta = (log_kappa_a - log_kappa_r).detach()
            gate  = torch.sigmoid(delta)              # [batch, 1]

            C = C + gate * kappa_a * torch.cos(mu_a)
            S = S + gate * kappa_a * torch.sin(mu_a)


        mu_joint        = torch.atan2(S, C)           # [batch, 1]
        kappa_joint     = torch.sqrt(C**2 + S**2 + eps)

        log_kappa_joint = torch.log(kappa_joint + eps).clamp(
            -4.0, LOG_KAPPA_MAX
        )

        return mu_joint, log_kappa_joint


def sample_von_mises(mu:        torch.Tensor,
                     log_kappa: torch.Tensor,
                     training:  bool = True) -> torch.Tensor:
    """Return mu + Normal(0, 1/kappa) noise during training, or mu at inference.

    This is a Gaussian approximation, not exact von Mises sampling. Samples
    are unwrapped angles in radians; downstream sine/cosine features are
    periodic. No approximation-error bound is asserted at low concentration."""
    if not training:
        return mu

    kappa = torch.exp(log_kappa)
    std   = (1.0 / (kappa + 1e-8)).sqrt()
    eps   = torch.randn_like(mu)
    return mu + std * eps


if __name__ == "__main__":
    import math

    B = 32


    mu_r = torch.zeros(B, 1)
    lk_r = torch.zeros(B, 1)          # kappa = 1
    mu_a = torch.full((B, 1), 0.5)
    lk_a = torch.ones(B, 1)           # kappa = e ≈ 2.7

    poe = ProductOfExperts()
    mu_j, lk_j = poe(mu_r, lk_r, mu_a, lk_a)

    assert mu_j.shape == (B, 1)
    assert lk_j.shape == (B, 1)


    assert 0.0 < mu_j.mean().item() < 0.5 + 1e-4


    assert lk_j.mean().item() > lk_r.mean().item()


    assert lk_j.max().item() <= LOG_KAPPA_MAX + 1e-4
    assert lk_j.min().item() >= -4.0 - 1e-4
    assert mu_j.abs().max().item() <= math.pi + 1e-4


    mu_j_rna, lk_j_rna = poe(mu_r, lk_r)

    assert torch.allclose(mu_j_rna, mu_r, atol=1e-5)


    z = sample_von_mises(mu_j, lk_j, training=True)
    assert z.shape == (B, 1)


    z_eval = sample_von_mises(mu_j, lk_j, training=False)
    assert torch.allclose(z_eval, mu_j)


    mu_r2 = torch.zeros(B, 1, requires_grad=True)
    lk_r2 = torch.zeros(B, 1, requires_grad=True)
    mu_a2 = torch.full((B, 1), 0.5, requires_grad=True)
    lk_a2 = torch.ones(B, 1,  requires_grad=True)

    mu_out, lk_out = poe(mu_r2, lk_r2, mu_a2, lk_a2)
    mu_out.sum().backward()

    assert mu_r2.grad is not None,\
        "mu_r2 must receive gradients"
    assert mu_a2.grad is not None,\
        "mu_a2 must receive gradients"
    assert lk_r2.grad is not None,\
        "lk_r2 must receive gradients"


    #   gate = sigmoid(lk_a2 - lk_r2).detach()


    #   C = C + gate * kappa_a * cos(mu_a2)

    assert lk_a2.grad is not None,\
        "lk_a2 must receive gradients through kappa_a"

    print("poe: self-checks passed")
