from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

try:
    from ..common import (
        align_with_cyclops_official_prior,
        load_cyclops_alignment_prior,
        load_gene_names,
        load_method_input,
        require_new_directory,
        sha256_file,
        write_json,
        write_phase_table,
    )
except ImportError:
    from reproduce.benchmarks.phase_inference.methods.common import (
        align_with_cyclops_official_prior,
        load_cyclops_alignment_prior,
        load_gene_names,
        load_method_input,
        require_new_directory,
        sha256_file,
        write_json,
        write_phase_table,
    )


def run(args: argparse.Namespace) -> None:
    method_input = args.input.resolve(strict=True)
    gene_names = args.gene_names.resolve(strict=True)
    vendor = args.vendor.resolve(strict=True)
    orientation_prior = args.orientation_prior.resolve(strict=True)
    output = require_new_directory(args.output)
    sys.path.insert(0, str(vendor))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from sklearn.preprocessing import scale
    import tensorflow as tf
    from cyclum.tuning import CyclumAutoTune

    np.random.seed(args.seed)
    if hasattr(tf.random, "set_seed"):
        tf.random.set_seed(args.seed)
    else:
        tf.set_random_seed(args.seed)
    data = load_method_input(method_input)
    genes = load_gene_names(gene_names, data["x_rna"].shape[1])
    standardized = scale(data["x_rna"], axis=0, with_mean=True, with_std=True).astype(np.float32)
    if not np.isfinite(standardized).all():
        raise ValueError("Cyclum standardized expression contains non-finite values")
    model = CyclumAutoTune(
        standardized,
        max_linear_dims=args.max_linear_dims,
        epochs=args.autotune_epochs,
        rate=args.learning_rate,
        verbose=args.verbose,
        encoder_width=[30, 20],
    )
    history = model.train(
        standardized,
        epochs=args.final_epochs,
        rate=args.learning_rate,
        verbose=args.verbose,
    )
    losses = np.asarray(history.history["loss"], dtype=np.float64)
    if losses.size != args.final_epochs or not np.isfinite(losses).all():
        raise RuntimeError("Cyclum final fit did not complete with finite epoch losses")
    loss_path = output / "training_loss.csv"
    with loss_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "loss"])
        writer.writerows(enumerate(losses.tolist(), start=1))
    raw = np.asarray(model.predict_pseudotime(standardized), dtype=np.float64).reshape(-1)
    raw_path = output / "native_phase.csv"
    orientation_path = output / "orientation.json"
    write_phase_table(raw_path, data["row_id"], raw, column="native_phase_rad")
    prior_rows = load_cyclops_alignment_prior(orientation_prior)
    outputs = {"native_phase.csv": {"sha256": sha256_file(raw_path)}}
    scientific_status = "FIT_COMPLETE_ALIGNMENT_REJECT"
    try:
        aligned, orientation = align_with_cyclops_official_prior(raw, data["x_rna"], genes, prior_rows)
        prediction_path = output / "predictions.csv"
        write_phase_table(prediction_path, data["row_id"], aligned)
        outputs["predictions.csv"] = {"sha256": sha256_file(prediction_path)}
        scientific_status = "FIT_COMPLETE_ALIGNED"
    except RuntimeError as error:
        orientation = {
            "rule": "official_cyclops_17_gene_corrected_cosinor_alignment",
            "status": "REJECT",
            "reason": str(error),
            "fit_truth_used": False,
            "evaluation_truth_used": False,
        }
    write_json(orientation_path, orientation)
    outputs["orientation.json"] = {"sha256": sha256_file(orientation_path)}
    outputs["training_loss.csv"] = {"sha256": sha256_file(loss_path)}
    write_json(output / "method_manifest.json", {
        "schema_version": "stage1-official-rerun-method-1.0",
        "technical_status": "PASS",
        "scientific_status": scientific_status,
        "method": "Cyclum",
        "implementation": "official_CyclumAutoTune",
        "truth_used": False,
        "input": {"path": str(method_input), "sha256": sha256_file(method_input)},
        "gene_names": {"path": str(gene_names), "sha256": sha256_file(gene_names)},
        "orientation_prior": {
            "path": str(orientation_prior),
            "sha256": sha256_file(orientation_prior),
            "role": "post_fit_coordinate_alignment_only",
        },
        "preprocessing": "gene_wise_standardization_of_log1p_rna_no_pca",
        "parameters": {
            "seed": args.seed,
            "max_linear_dims": args.max_linear_dims,
            "autotune_epochs": args.autotune_epochs,
            "final_epochs": args.final_epochs,
            "learning_rate": args.learning_rate,
            "encoder_width": [30, 20],
        },
        "outputs": outputs,
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gene-names", required=True, type=Path)
    parser.add_argument("--vendor", required=True, type=Path)
    parser.add_argument("--orientation-prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-linear-dims", type=int, default=5)
    parser.add_argument("--autotune-epochs", type=int, default=500)
    parser.add_argument("--final-epochs", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--verbose", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
