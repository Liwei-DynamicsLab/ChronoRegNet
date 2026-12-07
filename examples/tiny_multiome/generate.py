"""Generate invented paired or RNA-only inputs for software checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from chronoregnet.clockvae.config import ANCHOR_GENES_MOUSE, ModelConfig


def file_record(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def generate(output: Path, seed: int = 42, *, rna_only: bool = False) -> Path:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    config = ModelConfig(species="mouse")
    n_cells = 1000
    cell_type = np.repeat(np.arange(4), n_cells // 4)
    sample = np.tile(np.arange(n_cells // 4) % 6, 4)
    sample_zt = np.arange(0, 24, 4, dtype=np.float32)
    theta = np.mod(sample_zt[sample] * (2 * np.pi / 24) + rng.normal(0, 0.12, n_cells), 2 * np.pi)
    genes = np.array([*ANCHOR_GENES_MOUSE, *[f"ToyGene{i:04d}" for i in range(config.n_hvg)]])
    cell_ids = np.array([f"toy_cell_{i:04d}" for i in range(n_cells)])
    offset = rng.uniform(0, 2 * np.pi, len(genes))
    rates = np.exp(1.2 + 0.6 * np.cos(theta[:, None] - offset) + cell_type[:, None] * 0.05)
    rna = rng.poisson(rates).astype(np.float32)
    arrays = {
        "x_rna": np.log1p(rna), "x_rna_raw": rna,
        "theta_true": theta.astype(np.float32), "ct_labels": cell_type,
        "sample_ids": sample, "sample_zt": sample_zt,
        "condition_ids": np.zeros(n_cells, dtype=np.int64), "cell_ids": cell_ids,
        "cell_type": np.array([f"CT{i + 1}" for i in cell_type]),
        "condition": np.repeat("toy", n_cells),
    }
    if not rna_only:
        atac = rng.poisson(0.7 * rates + 0.5).astype(np.float32)
        arrays.update(x_atac=np.log1p(atac), x_atac_raw=atac)
    for name, values in arrays.items():
        np.save(output / f"{name}.npy", values, allow_pickle=False)
    (output / "gene_names.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
    metadata = pd.DataFrame({"cell_id": cell_ids, "cell_type": arrays["cell_type"],
                             "condition": arrays["condition"], "sample_zt_h": sample_zt[sample]})
    metadata.to_csv(output / "cell_metadata.csv", index=False)

    small_indices = np.arange(len(ANCHOR_GENES_MOUSE), len(ANCHOR_GENES_MOUSE) + 16)
    small_genes = genes[small_indices]
    np.save(output / "gene_names.npy", small_genes, allow_pickle=False)
    annotated = ad.AnnData(csr_matrix(rna[:, small_indices]),
                          obs=metadata.set_index("cell_id"),
                          var=pd.DataFrame(index=small_genes))
    annotated.write_h5ad(output / "rna_counts.h5ad")
    weights = np.array([[0.0 if tf == gene else 1.0 + ((tf + gene) % 5) / 10
                         for gene in range(16)] for tf in range(4)], dtype=np.float32)
    prior = csr_matrix(weights)
    mask = prior.copy()
    mask.data[:] = 1
    archive = {"tf_names": small_genes[:4], "gene_names": small_genes}
    for name, matrix in (("tfgb", mask), ("A_kg_raw", prior), ("A_kg", prior)):
        archive.update({f"{name}_data": matrix.data, f"{name}_indices": matrix.indices,
                        f"{name}_indptr": matrix.indptr, f"{name}_shape": np.array(matrix.shape)})
    np.savez_compressed(output / "toy_skeleton.npz", **archive)
    manifest = {
        "seed": seed, "cells": n_cells, "phase_features": len(genes), "grn_genes": 16,
        "modalities": ["RNA"] if rna_only else ["RNA", "ATAC"],
        "source": "Entirely invented software fixture; no biological samples or benchmark results.",
        "prior": "Deterministic toy candidate weights; no motif scan or prior biological knowledge.",
        "truth_usage": "theta_true is retained for diagnostics only; GRN inputs use fitted phase posteriors.",
        "generator": file_record(Path(__file__)),
        "files": {path.name: file_record(path) for path in sorted(output.iterdir())},
    }
    (output / "fixture_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rna-only", action="store_true", help="Do not generate ATAC matrices")
    arguments = parser.parse_args()
    generate(arguments.output, arguments.seed, rna_only=arguments.rna_only)
