from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np

try:
    from ..common import (
        align_with_cyclops_official_prior,
        load_cyclops_liver_seed_genes,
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
        load_cyclops_liver_seed_genes,
        load_cyclops_alignment_prior,
        load_gene_names,
        load_method_input,
        require_new_directory,
        sha256_file,
        write_json,
        write_phase_table,
    )


def require_legacy_julia(path: Path) -> str:
    completed = subprocess.run([str(path), "--version"], check=True, capture_output=True, text=True)
    version = completed.stdout.strip() or completed.stderr.strip()
    if "julia version 0.6." not in version.lower():
        raise RuntimeError(f"Official legacy CYCLOPS requires Julia 0.6.x; observed: {version}")
    return version


def write_expression(path: Path, expression: np.ndarray, genes: list[str], row_ids: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["probe", "gene", "platform", *row_ids.astype(str).tolist()])
        for index, gene in enumerate(genes):
            writer.writerow([gene, gene, "RNA", *expression[:, index].astype(float).tolist()])


def run(args: argparse.Namespace) -> None:
    method_input = args.input.resolve(strict=True)
    gene_names = args.gene_names.resolve(strict=True)
    vendor = args.vendor.resolve(strict=True)
    julia = args.julia.resolve(strict=True)
    orientation_prior = args.orientation_prior.resolve(strict=True)
    version = require_legacy_julia(julia)
    source = vendor / "PNAS_CYCLOPS_PROGRAM_SCRIPTS_REVISION_UPLOAD" / "CYCLOPS_v6_2a_AutoEncoderModule.jl"
    seed_source = vendor / "SeedGenes" / "BHTC_cyclers.csv"
    if not source.is_file() or not seed_source.is_file():
        raise FileNotFoundError("Official CYCLOPS source or seed table is missing")
    output = require_new_directory(args.output)
    data = load_method_input(method_input)
    genes = load_gene_names(gene_names, data["x_rna"].shape[1])
    seed_genes = load_cyclops_liver_seed_genes(seed_source)
    available = [gene for gene in seed_genes if gene in set(genes)]
    if len(available) < 3:
        raise ValueError("Fewer than three official mouse-liver CYCLOPS seed genes are available")
    native = output / "native_cyclops"
    native.mkdir()
    expression_path = native / "gene_by_cell_log1p.csv"
    seed_path = native / "mouse_liver_seed_genes.txt"
    raw_phase_path = native / "raw_phase.tsv"
    selected_seed_path = native / "selected_seed_genes.tsv"
    metrics_path = native / "global_metrics.tsv"
    write_expression(expression_path, data["x_rna"], genes, data["row_id"])
    seed_path.write_text("\n".join(available) + "\n", encoding="utf-8")
    driver = Path(__file__).resolve().parent / "cyclops_legacy_official.jl"
    subprocess.run([
        str(julia),
        str(driver),
        str(vendor),
        str(expression_path),
        str(seed_path),
        str(raw_phase_path),
        str(selected_seed_path),
        str(metrics_path),
        str(args.n_trials),
        str(args.seed),
    ], check=True)
    raw = np.loadtxt(raw_phase_path, dtype=np.float64, delimiter="\t", skiprows=1, usecols=1)
    if raw.shape != (len(data["row_id"]),) or not np.isfinite(raw).all():
        raise ValueError("CYCLOPS raw phases are invalid or not row aligned")
    native_table = output / "native_phase.csv"
    orientation_path = output / "orientation.json"
    write_phase_table(native_table, data["row_id"], raw, column="native_phase_rad")
    prior_rows = load_cyclops_alignment_prior(orientation_prior)
    outputs = {
        "native_phase.csv": {"sha256": sha256_file(native_table)},
        "selected_seed_genes.tsv": {"sha256": sha256_file(selected_seed_path)},
        "global_metrics.tsv": {"sha256": sha256_file(metrics_path)},
    }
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
    write_json(output / "method_manifest.json", {
        "schema_version": "stage1-official-rerun-method-1.0",
        "technical_status": "PASS",
        "scientific_status": scientific_status,
        "method": "CYCLOPS",
        "implementation": "official_legacy_julia",
        "truth_used": False,
        "julia_version": version,
        "julia_sha256": sha256_file(julia),
        "input": {"path": str(method_input), "sha256": sha256_file(method_input)},
        "gene_names": {"path": str(gene_names), "sha256": sha256_file(gene_names)},
        "seed_source": {"path": str(seed_source), "sha256": sha256_file(seed_source)},
        "orientation_prior": {
            "path": str(orientation_prior),
            "sha256": sha256_file(orientation_prior),
            "role": "official_cyclops_post_fit_alignment",
        },
        "preprocessing": "official_getseed_dispersion_svd_on_log1p_rna",
        "parameters": {
            "seed": args.seed,
            "n_trials": args.n_trials,
            "max_cv": 0.75,
            "min_cv": 0.07,
            "min_mean": 0.0,
            "blunt_quantile": 0.99,
            "svd_fraction": 0.85,
            "svd_increment": 0.03,
            "svd_max_components": 30,
            "candidate_liver_seed_genes": len(available),
        },
        "outputs": outputs,
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gene-names", required=True, type=Path)
    parser.add_argument("--vendor", required=True, type=Path)
    parser.add_argument("--julia", required=True, type=Path)
    parser.add_argument("--orientation-prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-trials", type=int, default=40)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
