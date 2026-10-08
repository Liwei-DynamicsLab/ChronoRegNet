"""Run the original Cyclum package as a generic cyclic Stage1 baseline."""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
sys.path[:0] = [str(BENCH_ROOT), str(VENDOR_ROOT)]
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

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


def run_cyclum(method_input: Path, gene_names: Path, acrophase_prior: Path, output: Path, n_pca: int, epochs: int, seed: int) -> Path:
    if n_pca < 2 or epochs < 1:
        raise ValueError("n_pca must be >=2 and epochs must be positive")
    np.random.seed(seed)
    try:
        import tensorflow as tf
        from sklearn.decomposition import PCA
        from cyclum.tuning import CyclumAutoTune
    except ImportError as error:
        raise RuntimeError("Cyclum benchmark environment is not available") from error
    if hasattr(tf.random, "set_seed"):
        tf.random.set_seed(seed)
    else:
        tf.set_random_seed(seed)
    method_input = method_input.resolve(strict=True)
    gene_names = gene_names.resolve(strict=True)
    acrophase_prior = acrophase_prior.resolve(strict=True)
    data = load_method_input(method_input)
    genes = load_gene_names(gene_names, data["x_rna"].shape[1])
    prior = load_acrophase_prior(acrophase_prior)
    output = require_new_directory(output)
    pca = PCA(n_components=min(n_pca, *data["x_rna"].shape), random_state=seed)
    reduced = pca.fit_transform(data["x_rna"]).astype(np.float32)
    model = CyclumAutoTune(reduced, epochs=epochs, verbose=max(1, min(100, epochs)))
    history = model.train(reduced, epochs=epochs, verbose=max(1, min(100, epochs)), rate=1e-4)
    losses = np.asarray(history.history["loss"], dtype=np.float64)
    if losses.shape != (epochs,) or not np.isfinite(losses).all():
        raise RuntimeError("Cyclum final fit did not complete with finite losses")
    loss_path = output / "training_loss.csv"
    with loss_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "loss"])
        writer.writerows(enumerate(losses.tolist(), start=1))
    raw_phase = np.asarray(model.predict_pseudotime(reduced), dtype=np.float64).reshape(-1)
    aligned, orientation = align_with_acrophase_prior(raw_phase, data["x_rna"], genes, prior)
    predictions = output / "predictions.csv"
    write_predictions(predictions, data["row_id"], aligned)
    write_json(output / "orientation.json", orientation)
    write_json(
        output / "method_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "technical_status": "PASS",
            "method": "Cyclum",
            "mode": "autotuned_then_fitted_cyclic_baseline",
            "truth_used": False,
            "inputs": {
                "method_input": {"path": str(method_input), "sha256": sha256_file(method_input)},
                "gene_names": {"path": str(gene_names), "sha256": sha256_file(gene_names)},
                "acrophase_prior": {"path": str(acrophase_prior), "sha256": sha256_file(acrophase_prior)},
            },
            "parameters": {"n_pca": n_pca, "autotune_epochs": epochs, "final_fit_epochs": epochs,
                           "final_fit_rate": 1e-4, "seed": seed},
            "final_fit_completed": True,
            "outputs": {
                "predictions.csv": {"sha256": sha256_file(predictions)},
                "orientation.json": {"sha256": sha256_file(output / "orientation.json")},
                "training_loss.csv": {"sha256": sha256_file(loss_path)},
            },
        },
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gene-names", required=True, type=Path)
    parser.add_argument("--acrophase-prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-pca", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_cyclum(args.input, args.gene_names, args.acrophase_prior, args.output, args.n_pca, args.epochs, args.seed)


if __name__ == "__main__":
    main()
