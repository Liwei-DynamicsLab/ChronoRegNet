"""Predict clock phase from periodic latent features and concentration."""

from __future__ import annotations
from typing import List, Optional

import torch
import torch.nn as nn


class PhasePredictor(nn.Module):
    """Map cos(z), sin(z) and exp(log_kappa) to a predicted mean direction.

    Concentration is an input feature, not a calibrated uncertainty interval
    for this nonlinear prediction head."""


    _INPUT_DIM: int = 3

    def __init__(self,
                 hidden_dims: Optional[List[int]] = None,
                 dropout:     float = 0.05) -> None:
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 64]


        layers = []
        prev   = self._INPUT_DIM
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            prev = h


        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self,
                z_phase:   torch.Tensor,
                log_kappa: torch.Tensor) -> torch.Tensor:
        """Return predicted phase in radians with shape (batch, 1)."""

        kappa = torch.exp(log_kappa)             # [batch, 1]


        feat = torch.cat([
            torch.cos(z_phase),
            torch.sin(z_phase),
            kappa,
        ], dim=-1)                               # [batch, 3]

        out = self.net(feat)                     # [batch, 2]


        theta_hat = torch.atan2(out[:, 1:2],
                                out[:, 0:1])     # [batch, 1]
        return theta_hat


def circular_mae(theta_pred: torch.Tensor,
                 theta_true: torch.Tensor) -> torch.Tensor:
    """Legacy MAE in radians for truth in [0, 2*pi], with -1 marking missing labels.

    The legacy mask is truth > -0.5; an all-missing batch returns zero.
    Callers must exclude such batches from reported accuracy."""

    valid = (theta_true > -0.5).squeeze()
    if valid.sum() == 0:
        return torch.tensor(0.0,
                            device=theta_pred.device)

    pred = theta_pred.squeeze()[valid]
    true = theta_true.squeeze()[valid]

    diff = pred - true
    err  = torch.abs(
        torch.atan2(torch.sin(diff), torch.cos(diff))
    )
    return err.mean()


def circular_mean(theta: torch.Tensor) -> torch.Tensor:
    """Return the direction of the first circular moment; undefined at zero resultant."""
    return torch.atan2(
        torch.sin(theta).mean(),
        torch.cos(theta).mean()
    )


def zt_to_rad(sample_zt: torch.Tensor,
              period:   float = 24.0) -> torch.Tensor:
    """Convert sample hours to a principal angle using the specified period."""
    raw = (sample_zt / period) * 2.0 * torch.pi

    return torch.atan2(torch.sin(raw), torch.cos(raw))


if __name__ == "__main__":
    import math

    B = 32

    predictor = PhasePredictor(
        hidden_dims=[128, 64], dropout=0.05
    )
    predictor.eval()

    z_phase   = torch.randn(B, 1)
    log_kappa = torch.zeros(B, 1)    # kappa = 1

    theta_hat = predictor(z_phase, log_kappa)


    assert theta_hat.shape == (B, 1),\
        f"Expected ({B}, 1), received {theta_hat.shape}"


    assert theta_hat.abs().max().item() <= math.pi + 1e-4


    theta_hat2 = predictor(z_phase + 2 * math.pi, log_kappa)
    assert torch.allclose(theta_hat, theta_hat2, atol=1e-5),\
        "Periodicity check failed for z and z+2*pi"


    assert circular_mae(theta_hat, theta_hat).item() < 1e-5


    mae_pi = circular_mae(
        theta_hat, theta_hat + math.pi
    )
    assert abs(mae_pi.item() - math.pi) < 1e-4,\
        f"MAE(+pi): expected {math.pi:.4f}, received {mae_pi.item():.4f}"


    a = torch.zeros(B, 1)
    b = torch.full((B, 1), 2 * math.pi)
    assert circular_mae(a, b).item() < 1e-5


    theta_mixed = torch.cat([
        torch.full((B // 2, 1), -1.0),
        theta_hat[:B // 2],
    ])
    mae_filtered = circular_mae(theta_hat, theta_mixed)
    assert mae_filtered.item() >= 0.0


    theta_same = torch.full((B, 1), 1.23)
    assert abs(circular_mean(theta_same).item() - 1.23) < 1e-4


    zt = torch.tensor([0., 6., 12., 18., 24.])
    rad = zt_to_rad(zt)
    assert abs(rad[0].item()) < 1e-5,          "ZT0  → 0"
    assert abs(rad[1].item() - math.pi/2) < 1e-4, "ZT6  → π/2"
    assert abs(abs(rad[2].item()) - math.pi) < 1e-4, "ZT12 → ±π"
    assert abs(rad[4].item()) < 1e-5,          "ZT24 must wrap to zero"


    lk_high = torch.full((B, 1), 3.0)   # kappa ≈ 20
    lk_low  = torch.full((B, 1), -3.0)  # kappa ≈ 0.05
    out_high = predictor(z_phase, lk_high)
    out_low  = predictor(z_phase, lk_low)
    assert not torch.allclose(out_high, out_low),\
        "Different kappa inputs should affect the output"


    z2  = torch.randn(B, 1, requires_grad=True)
    lk2 = torch.zeros(B, 1, requires_grad=True)
    predictor(z2, lk2).sum().backward()
    assert z2.grad  is not None, "z_phase did not receive gradients"
    assert lk2.grad is not None, "log_kappa did not receive gradients"

    print("phase_predictor: self-checks passed")
