"""Run Tempo with raw RNA counts and actual v31 gene identifiers."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
sys.path[:0] = [str(BENCH_ROOT), str(VENDOR_ROOT)]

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


def _write_tempo_prior(prior_rows: list[dict[str, float | str]], directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=False)
    prior_path = directory / "gene_acrophase_prior.csv"
    with prior_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["gene", "prior_acrophase_loc", "prior_acrophase_concentration"])
        writer.writeheader()
        for row in prior_rows:
            writer.writerow({
                "gene": row["gene"],
                "prior_acrophase_loc": row["acrophase_rad"],
                "prior_acrophase_concentration": row["weight"],
            })
    core_path = directory / "core_clock_genes.txt"
    core_path.write_text("\n".join(str(row["gene"]) for row in prior_rows) + "\n", encoding="utf-8")
    return prior_path, core_path


def _posterior_path(native_output: Path) -> Path:
    results = native_output / "tempo_results"
    optimal = results / "opt" / "cell_posterior.tsv"
    if optimal.is_file():
        return optimal
    candidates = [p / "cell_phase_estimation" / "cell_posterior.tsv"
                  for p in results.iterdir() if p.is_dir() and p.name.isdigit()] if results.is_dir() else []
    candidates = [p for p in candidates if p.is_file()]
    if len(candidates) != 1:
        raise ValueError("Tempo requires an optimal posterior or exactly one completed algorithm step")
    return candidates[0]


def _native_evidence(native_output: Path) -> dict[str, float | int | bool | str]:
    evidence = native_output / "evidence"
    null_path = evidence / "null_log_evidence_vec.txt"
    fitted_path = evidence / "step_0_clock_evidence.txt"
    if not null_path.is_file() or not fitted_path.is_file():
        raise FileNotFoundError("Tempo did not emit the native model-evidence comparison")
    null = np.atleast_1d(np.loadtxt(null_path, dtype=np.float64))
    fitted = float(fitted_path.read_text(encoding="utf-8"))
    if not np.isfinite(null).all() or not np.isfinite(fitted):
        raise ValueError("Tempo model evidence contains non-finite values")
    threshold = float(np.log10(1.5))
    comparison = float((fitted - np.max(null)) / np.log(10))
    optimal = native_output / "tempo_results" / "opt" / "cell_posterior.tsv"
    passed = comparison >= threshold
    if optimal.is_file() != passed:
        raise RuntimeError("Tempo native posterior and evidence-gate decision disagree")
    return {
        "log10_bayes_factor": comparison,
        "threshold": threshold,
        "passed": passed,
        "null_replicates": int(null.size),
        "null_operation": "permutation_of_complete_gene_columns",
        "posterior_status": "native_optimal" if passed else "intermediate_step_0",
    }


def _read_phase(native_output: Path, row_ids: np.ndarray) -> np.ndarray:
    import pandas as pd

    table = pd.read_csv(_posterior_path(native_output), sep="\t", dtype={"barcode": str})
    if "barcode" not in table.columns:
        raise KeyError("Tempo posterior lacks barcode column")
    if table["barcode"].isna().any() or table["barcode"].duplicated().any():
        raise ValueError("Tempo posterior barcode axis contains missing or duplicate identifiers")
    table = table.set_index("barcode")
    if len(row_ids) != len(table) or set(row_ids.astype(str)) != set(table.index):
        raise ValueError("Tempo posterior barcode axis is not aligned with method input")
    bins = sorted((name for name in table.columns if name.startswith("bin_")), key=lambda name: int(name.split("_")[1]))
    if len(bins) < 4 or bins != [f"bin_{i}" for i in range(len(bins))]:
        raise ValueError("Tempo posterior requires a contiguous zero-based phase grid")
    probabilities = table.loc[row_ids.astype(str), bins].to_numpy(dtype=np.float64)
    mass = probabilities.sum(axis=1, keepdims=True)
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(mass <= 0):
        raise ValueError("Tempo posterior contains invalid probability mass")
    probabilities = probabilities / mass
    angles = 2 * np.pi * np.arange(len(bins)) / len(bins)
    sine, cosine = probabilities @ np.sin(angles), probabilities @ np.cos(angles)
    if np.any(np.hypot(sine, cosine) <= 1e-12):
        raise ValueError("Tempo posterior has an undefined circular mean")
    return np.arctan2(sine, cosine) % (2 * np.pi)


def run_tempo(method_input: Path, gene_names: Path, acrophase_prior: Path, output: Path, max_epochs: int, phase_grid: int, seed: int) -> Path:
    if max_epochs < 1 or phase_grid < 4:
        raise ValueError("max_epochs must be positive and phase_grid must be at least 4")
    try:
        import anndata
        import pandas as pd
        import torch
        from tempo import unsupervised_alg
    except ImportError as error:
        raise RuntimeError("Tempo benchmark environment is not available") from error
    np.random.seed(seed)
    torch.manual_seed(seed)
    method_input = method_input.resolve(strict=True)
    gene_names = gene_names.resolve(strict=True)
    acrophase_prior = acrophase_prior.resolve(strict=True)
    data = load_method_input(method_input)
    genes = load_gene_names(gene_names, data["x_rna"].shape[1])
    prior_rows = load_acrophase_prior(acrophase_prior)
    absent = sorted({str(row["gene"]) for row in prior_rows} - set(genes))
    if absent:
        raise ValueError("Frozen Tempo prior genes missing from v31 axis: " + ", ".join(absent))
    output = require_new_directory(output)
    prior_path, core_path = _write_tempo_prior(prior_rows, output / "frozen_prior")
    counts = np.asarray(data["x_rna_raw"], dtype=np.int32)
    adata = anndata.AnnData(
        X=counts,
        obs=pd.DataFrame(index=data["row_id"].astype(str)),
        var=pd.DataFrame(index=genes),
    )
    native = output / "native_tempo"
    unsupervised_alg.run(
        adata=adata,
        folder_out=str(native),
        gene_acrophase_prior_path=str(prior_path),
        core_clock_gene_path=str(core_path),
        cell_phase_prior_path=None,
        reference_gene="Arntl",
        use_noninformative_phase_prior=True,
        use_nb=True,
        est_mean_disp_relationship=True,
        vi_max_epochs=max_epochs,
        vi_print_epoch_loss=False,
        use_clock_input_only=False,
        use_clock_output_only=True,
        use_de_novo_cycler_detection=False,
        max_num_alg_steps=1,
        vi_batch_size=min(3_000, len(data["row_id"])),
        num_phase_grid_points=phase_grid,
        num_phase_est_cell_samples=3,
        num_phase_est_gene_samples=3,
        num_harmonic_est_cell_samples=3,
        num_harmonic_est_gene_samples=3,
    )
    evidence = _native_evidence(native)
    raw_phase = _read_phase(native, data["row_id"])
    phase, orientation = align_with_acrophase_prior(
        raw_phase,
        data["x_rna"],
        genes,
        prior_rows,
    )
    orientation_path = output / "orientation.json"
    write_json(orientation_path, orientation)
    predictions = output / "predictions.csv"
    write_predictions(predictions, data["row_id"], phase)
    write_json(
        output / "method_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "technical_status": "PASS",
            "method": "Tempo",
            "mode": "official_unsupervised_alg_frozen_prior_oriented",
            "truth_used": False,
            "scientific_status": "NATIVE_GATE_PASS" if evidence["passed"] else "EXPLORATORY_NATIVE_GATE_FAILED",
            "native_evidence_gate": evidence,
            "inputs": {
                "method_input": {"path": str(method_input), "sha256": sha256_file(method_input)},
                "gene_names": {"path": str(gene_names), "sha256": sha256_file(gene_names)},
                "acrophase_prior": {"path": str(acrophase_prior), "sha256": sha256_file(acrophase_prior)},
                "native_posterior": {"path": str(_posterior_path(native)), "sha256": sha256_file(_posterior_path(native))},
            },
            "parameters": {"max_epochs": max_epochs, "phase_grid": phase_grid, "seed": seed, "input": "raw_rna_counts"},
            "outputs": {
                "predictions.csv": {"sha256": sha256_file(predictions)},
                "orientation.json": {"sha256": sha256_file(orientation_path)},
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
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--phase-grid", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_tempo(args.input, args.gene_names, args.acrophase_prior, args.output, args.max_epochs, args.phase_grid, args.seed)


if __name__ == "__main__":
    main()
