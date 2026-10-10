"""Run the user-authored PyTorch CYCLOPS reimplementation on the v31 cohort.

This conditional fallback is not an official CYCLOPS distribution.  It keeps
the original reimplementation's preprocessing, SVD, circular bottleneck
autoencoder, multi-start selection, and external-prior orientation rule while
using v31 gene names instead of a legacy fixed gene-column order.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
from scipy import linalg

BENCH_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH_ROOT))

from benchmark_core import (  # noqa: E402
    SCHEMA_VERSION,
    align_with_acrophase_prior,
    load_acrophase_prior,
    load_gene_names,
    load_method_input,
    require_new_directory,
    sha256_file,
    write_json,
    write_predictions,
)

LEGACY_REFERENCE = "historical_cyclops_pytorch_reimplementation"
LEGACY_REFERENCE_SHA256 = "12F363255EDB07AEDF9B1514FEDBB142E4A9634CAA927704BCF0DAEBB929BD46"


def blunt_and_normalize(expression: np.ndarray, lo_q: float = 0.025, hi_q: float = 0.975) -> np.ndarray:
    """Apply the robust gene-wise preprocessing used by the original rewrite."""
    lower = np.quantile(expression, lo_q, axis=1, keepdims=True)
    upper = np.quantile(expression, hi_q, axis=1, keepdims=True)
    clipped = np.clip(expression, lower, upper)
    mean = clipped.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = np.where(mean != 0, (clipped - mean) / mean, 0.0)
    return normalized.astype(np.float32, copy=False)


def svd_eigengenes(expression: np.ndarray, max_dims: int, var_thresh: float = 0.99, scale: float = 10.0) -> tuple[np.ndarray, int, float]:
    """Return the leading sample eigengenes from the original rewrite's SVD step."""
    if max_dims < 2:
        raise ValueError("n_svd_dims must be at least two")
    _, singular_values, vt = linalg.svd(expression, full_matrices=False, lapack_driver="gesdd")
    variance = np.cumsum(singular_values**2) / np.sum(singular_values**2)
    n_keep = max(2, int(np.sum(variance <= var_thresh)))
    n_keep = min(n_keep, max_dims, vt.shape[0])
    return (scale * vt[:n_keep, :]).astype(np.float32, copy=False), n_keep, float(variance[n_keep - 1])


def train_cyclops(eigengenes: np.ndarray, n_models: int, max_steps: int, learning_rate: float, seed: int, device: str):
    """Fit the original two-dimensional normalized-bottleneck autoencoder."""
    if n_models < 1 or max_steps < 1 or learning_rate <= 0:
        raise ValueError("n_models, max_steps, and learning_rate must be positive")
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device is unavailable: {device}")
    torch_device = torch.device(device)
    torch.manual_seed(seed)
    features = torch.as_tensor(eigengenes.T, dtype=torch.float32, device=torch_device)
    n_dims = int(features.shape[1])

    class CircularAutoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(n_dims, 2)
            self.decoder = nn.Linear(2, n_dims)

        def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            bottleneck = functional.normalize(self.encoder(value), p=2, dim=1)
            return self.decoder(bottleneck), bottleneck

    best_loss = float("inf")
    best_model = None
    for model_index in range(n_models):
        torch.manual_seed(seed + model_index)
        model = CircularAutoencoder().to(torch_device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        for _ in range(max_steps):
            optimizer.zero_grad(set_to_none=True)
            reconstruction, _ = model(features)
            loss = functional.mse_loss(reconstruction, features)
            loss.backward()
            optimizer.step()
        final_loss = float(loss.detach().cpu())
        if final_loss < best_loss:
            best_loss = final_loss
            best_model = copy.deepcopy(model).cpu()
    if best_model is None:
        raise RuntimeError("CYCLOPS reimplementation did not produce a fitted model")
    return best_model, best_loss


def get_raw_phases(model, eigengenes: np.ndarray) -> np.ndarray:
    """Extract the circular coordinate without inspecting evaluation truth."""
    import torch

    features = torch.as_tensor(eigengenes.T, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        bottleneck = torch.nn.functional.normalize(model.encoder(features), p=2, dim=1).numpy()
    return np.arctan2(bottleneck[:, 1], bottleneck[:, 0]) % (2 * np.pi)


def run_cyclops_reimplementation(
    method_input: Path,
    gene_names: Path,
    acrophase_prior: Path,
    output: Path,
    n_models: int,
    max_steps: int,
    n_svd_dims: int,
    learning_rate: float,
    seed: int,
    device: str,
) -> Path:
    method_input = method_input.resolve(strict=True)
    gene_names = gene_names.resolve(strict=True)
    acrophase_prior = acrophase_prior.resolve(strict=True)
    data = load_method_input(method_input)
    genes = load_gene_names(gene_names, data["x_rna"].shape[1])
    prior = load_acrophase_prior(acrophase_prior)
    output = require_new_directory(output)

    normalized = blunt_and_normalize(data["x_rna"].T.astype(np.float32, copy=False))
    eigengenes, n_keep, cumulative_variance = svd_eigengenes(normalized, n_svd_dims)
    model, best_loss = train_cyclops(eigengenes, n_models, max_steps, learning_rate, seed, device)
    raw_phase = get_raw_phases(model, eigengenes)
    aligned_phase, orientation = align_with_acrophase_prior(raw_phase, data["x_rna"], genes, prior)

    predictions = output / "predictions.csv"
    write_predictions(predictions, data["row_id"], aligned_phase)
    write_json(output / "orientation.json", orientation)
    write_json(
        output / "training_summary.json",
        {
            "best_reconstruction_mse": best_loss,
            "n_cells": int(data["x_rna"].shape[0]),
            "n_features": int(data["x_rna"].shape[1]),
            "n_svd_dims_retained": n_keep,
            "svd_cumulative_variance": cumulative_variance,
        },
    )
    write_json(
        output / "method_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "technical_status": "PASS",
            "method": "CYCLOPS-reimplementation",
            "mode": "custom_pytorch_reimplementation_conditional_fallback",
            "official_cyclops": False,
            "truth_used": False,
            "algorithm_origin": {
                "legacy_reference": LEGACY_REFERENCE,
                "legacy_reference_sha256": LEGACY_REFERENCE_SHA256,
                "v31_adaptation": "gene-name prior matching replaces legacy fixed first-27-gene columns",
            },
            "inputs": {
                "method_input": {"path": str(method_input), "sha256": sha256_file(method_input)},
                "gene_names": {"path": str(gene_names), "sha256": sha256_file(gene_names)},
                "acrophase_prior": {"path": str(acrophase_prior), "sha256": sha256_file(acrophase_prior)},
            },
            "parameters": {
                "n_models": n_models,
                "max_steps": max_steps,
                "n_svd_dims": n_svd_dims,
                "learning_rate": learning_rate,
                "seed": seed,
                "device": device,
                "cpu_threads": {
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                    "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
                },
            },
            "outputs": {"predictions.csv": {"sha256": sha256_file(predictions)}},
        },
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gene-names", required=True, type=Path)
    parser.add_argument("--acrophase-prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-models", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--n-svd-dims", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_cyclops_reimplementation(
        args.input,
        args.gene_names,
        args.acrophase_prior,
        args.output,
        args.n_models,
        args.max_steps,
        args.n_svd_dims,
        args.learning_rate,
        args.seed,
        args.device,
    )


if __name__ == "__main__":
    main()
