"""Circular phase summaries and Fourier features for downstream models."""
from __future__ import annotations
import numpy as np


def _phase_vector(theta):
    values = np.asarray(theta)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Phase must be a nonempty finite vector in radians")
    return values


def compute_fourier_basis(theta: np.ndarray, n_harmonics: int = 2) -> np.ndarray:
    """Return cos(theta), sin(theta), cos(2*theta), sin(2*theta), ... ."""
    theta = _phase_vector(theta)
    if isinstance(n_harmonics, bool) or not isinstance(n_harmonics, (int, np.integer)) or n_harmonics < 1:
        raise ValueError("n_harmonics must be a positive integer")
    columns = [f(h * theta) for h in range(1, n_harmonics + 1) for f in (np.cos, np.sin)]
    return np.stack(columns, axis=1).astype(np.float32)


def phase_to_zt(theta: np.ndarray, period: float = 24.0) -> np.ndarray:
    """Convert phase radians to hours modulo a positive period."""
    theta = _phase_vector(theta)
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period must be finite and positive")
    result = (theta % (2 * np.pi) / (2 * np.pi) * period).astype(np.float32)
    return np.minimum(result, np.nextafter(np.float32(period), np.float32(0)))


def circular_mean_phase(theta: np.ndarray) -> float:
    theta = _phase_vector(theta)
    sine, cosine = np.sin(theta).mean(), np.cos(theta).mean()
    if np.hypot(sine, cosine) < 1e-12:
        raise ValueError("Circular mean is undefined for a zero resultant")
    return float(np.arctan2(sine, cosine))


def phase_consistency(theta: np.ndarray) -> float:
    """Mean resultant length; zero does not establish a uniform distribution."""
    theta = _phase_vector(theta)
    return float(np.clip(np.abs(np.exp(1j * theta).mean()), 0, 1))
