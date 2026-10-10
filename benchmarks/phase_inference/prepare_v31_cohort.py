"""Materialize the v31 Stage1 development cohort with a hard input/truth split.

This script is deliberately a data-preparation boundary, not a method runner.
It makes one archive that benchmark methods are permitted to read and a second
archive that only the evaluator may read.  In particular, sample ZT and the
continuous synthetic phase never appear in the method input archive.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmark_core import (SCHEMA_VERSION, load_gene_names, require_new_directory,
                            sha256_file, validate_method_input, validate_truth, write_json)


REQUIRED_SOURCE_KEYS = {
    "x_rna",
    "x_rna_raw",
    "x_atac",
    "theta_true",
    "t_true_h",
    "cell_type_id",
    "sample_id",
    "sample_zt",
    "condition_id",
}


def build_cohort(
    source_val_npz: Path,
    gene_names_path: Path,
    checkpoint: Path,
    output: Path,
    expected_cells: int = 10_000,
    expected_features: int = 2_000,
) -> Path:
    """Write an immutable v31 benchmark cohort into a new directory."""
    source_val_npz = source_val_npz.resolve(strict=True)
    gene_names_path = gene_names_path.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)

    with np.load(source_val_npz, allow_pickle=False) as archive:
        missing = sorted(REQUIRED_SOURCE_KEYS - set(archive.files))
        if missing:
            raise KeyError("v31 validation archive is missing: " + ", ".join(missing))
        source = {key: archive[key] for key in REQUIRED_SOURCE_KEYS}

    x_rna = source["x_rna"]
    if x_rna.ndim != 2 or x_rna.shape != (expected_cells, expected_features):
        raise ValueError(
            "Unexpected v31 validation matrix shape: "
            f"{x_rna.shape}; expected {(expected_cells, expected_features)}"
        )
    for key in ("x_rna_raw", "x_atac"):
        if source[key].shape != x_rna.shape:
            raise ValueError(f"{key} is not aligned to x_rna")
    for key in (
        "theta_true",
        "t_true_h",
        "cell_type_id",
        "sample_id",
        "sample_zt",
        "condition_id",
    ):
        if source[key].ndim != 1 or len(source[key]) != expected_cells:
            raise ValueError(f"{key} is not a {expected_cells}-cell vector")
    genes = load_gene_names(gene_names_path, expected_features)

    row_id = np.asarray(
        [f"v31_val_{index:05d}" for index in range(expected_cells)], dtype="U16"
    )
    candidate = {"row_id": row_id, **source}
    validate_method_input(candidate)
    validate_truth(candidate)
    float_limit = np.finfo(np.float32).max
    if np.any(source["x_rna"] > float_limit) or np.any(source["x_atac"] > float_limit):
        raise ValueError("Log-scale values exceed the float32 output range")
    output = require_new_directory(output)
    method_input = output / "method_input.npz"
    np.savez_compressed(
        method_input,
        row_id=row_id,
        x_rna=np.asarray(source["x_rna"], dtype=np.float32),
        x_rna_raw=np.asarray(np.rint(source["x_rna_raw"]), dtype=np.int32),
        x_atac=np.asarray(source["x_atac"], dtype=np.float32),
        cell_type_id=np.asarray(source["cell_type_id"], dtype=np.int16),
        condition_id=np.asarray(source["condition_id"], dtype=np.int16),
    )
    truth = output / "evaluation_truth.npz"
    np.savez_compressed(
        truth,
        row_id=row_id,
        theta_true=np.asarray(source["theta_true"], dtype=np.float64),
        t_true_h=np.asarray(source["t_true_h"], dtype=np.float64),
        cell_type_id=np.asarray(source["cell_type_id"], dtype=np.int16),
        sample_zt=np.asarray(source["sample_zt"], dtype=np.int16),
    )
    (output / "gene_names.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")

    write_json(
        output / "input_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "technical_status": "PASS",
            "dataset_id": "synthetic_stage1_v31_edge010_rna080_atac060_seed42",
            "cohort_role": "development_validation",
            "scientific_interpretation": (
                "This is a single-split development benchmark. The frozen ClockVAE "
                "checkpoint was selected without theta_true, but this cohort is not "
                "an independent external test set."
            ),
            "cells": expected_cells,
            "features": expected_features,
            "cell_axis": "row_id in method_input.npz and evaluation_truth.npz",
            "method_input_contract": {
                "allowed_fields": [
                    "row_id",
                    "x_rna",
                    "x_rna_raw",
                    "x_atac",
                    "cell_type_id",
                    "condition_id",
                ],
                "forbidden_fields": [
                    "theta_true",
                    "t_true_h",
                    "sample_zt",
                    "sample_id",
                ],
            },
            "inputs": {
                "source_val_npz": {
                    "path": str(source_val_npz),
                    "sha256": sha256_file(source_val_npz),
                },
                "source_gene_names": {
                    "path": str(gene_names_path),
                    "sha256": sha256_file(gene_names_path),
                },
                "frozen_clockvae_checkpoint": {
                    "path": str(checkpoint),
                    "sha256": sha256_file(checkpoint),
                },
            },
            "outputs": {
                "method_input.npz": {"sha256": sha256_file(method_input)},
                "evaluation_truth.npz": {"sha256": sha256_file(truth)},
                "gene_names.txt": {"sha256": sha256_file(output / "gene_names.txt")},
            },
        },
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-val-npz", required=True, type=Path)
    parser.add_argument("--gene-names", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-cells", type=int, default=10_000)
    parser.add_argument("--expected-features", type=int, default=2_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_cohort(
        source_val_npz=args.source_val_npz,
        gene_names_path=args.gene_names,
        checkpoint=args.checkpoint,
        output=args.output,
        expected_cells=args.expected_cells,
        expected_features=args.expected_features,
    )


if __name__ == "__main__":
    main()
