from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
from pathlib import Path

import numpy as np

try:
    from ..common import (
        load_gene_names,
        load_method_input,
        load_tempo_liver_prior,
        require_new_directory,
        sha256_file,
        write_json,
        write_phase_table,
    )
except ImportError:
    from reproduce.benchmarks.phase_inference.methods.common import (
        load_gene_names,
        load_method_input,
        load_tempo_liver_prior,
        require_new_directory,
        sha256_file,
        write_json,
        write_phase_table,
    )

SOURCE_HASHES = {
    "clock_posterior_opt.py": "b3c61b988064fe6491fda279b7f1f7fc8680299ca8f1570e4cc393707ba465a5",
    "gene_fit.py": "f1269b66c78f7ae8deb8fa88c7e7221cfc17d7bc63725b2a9a26b22dfc7ffd8a",
}

PATCH_SITES = {
    "clock_posterior_opt.py": (
        "torch.load('%s/params/%s.pt' % (folder_out, np.argmin(losses)))",
        "torch.load('%s/params/%s.pt' % (folder_out, np.argmin(np.asarray(losses, dtype=np.float64))))",
    ),
    "gene_fit.py": (
        "torch.load('%s/params/%s.pt' % (folder_out, np.argmin(losses)))",
        "torch.load('%s/params/%s.pt' % (folder_out, np.argmin(np.asarray(losses, dtype=np.float64))))",
    ),
}


def patch_runtime(vendor: Path, runtime: Path, posterior_cell_batch_size: int = 0) -> dict[str, dict[str, str]]:
    source = vendor / "tempo"
    if not source.is_dir():
        raise FileNotFoundError(f"Tempo package directory is missing: {source}")
    shutil.copytree(source, runtime / "tempo", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    records = {}
    for name, expected_hash in SOURCE_HASHES.items():
        original = source / name
        if sha256_file(original) != expected_hash:
            raise ValueError(f"Unexpected Tempo source hash for {name}")
        target = runtime / "tempo" / name
        text = target.read_text(encoding="utf-8")
        old, new = PATCH_SITES[name]
        if text.count(old) != 1:
            raise ValueError(f"Expected one numeric-checkpoint patch site in {name}")
        before = sha256_file(target)
        target.write_text(text.replace(old, new), encoding="utf-8")
        records[name] = {"before_sha256": before, "after_sha256": sha256_file(target)}
    if posterior_cell_batch_size:
        inference_sites = {
            "est_cell_phase_from_current_cyclers.py": (
                "82b862b20b8f54238e07a19a2f4b4c5982f274cf9144d12ad18527ff72d1c259",
                "theta_posterior_likelihood_init = cycler_gene_posterior_obj_init.compute_cell_phase_posterior_likelihood(cycler_gene_X,log_L,prior_theta_euclid_dist,num_gene_samples=100)",
            ),
            "clock_posterior_opt.py": (
                SOURCE_HASHES["clock_posterior_opt.py"],
                "optimal_theta_posterior_likelihood = optimal_clock_gene_posterior_obj.compute_cell_phase_posterior_likelihood(gene_X,log_L,prior_theta_euclid_dist,num_gene_samples=num_gene_samples)",
            ),
        }
        for name, (expected_hash, statement) in inference_sites.items():
            if sha256_file(source / name) != expected_hash:
                raise ValueError(f"Unexpected Tempo inference source hash for {name}")
            target = runtime / "tempo" / name
            text = target.read_text(encoding="utf-8")
            old = "\t" + statement
            if text.count(old) != 1:
                raise ValueError(f"Expected one inference-only patch site in {name}")
            target.write_text(text.replace(old, "\twith torch.no_grad():\n\t\t" + statement), encoding="utf-8")
            records.setdefault(name, {"before_sha256": sha256_file(source / name)})
            records[name]["after_sha256"] = sha256_file(target)
        expected = "43598f0a2fdf47c134070b84eab0e74981203ceba8453a4995595449a907b011"
        if sha256_file(source / "compute_cell_posterior.py") != expected:
            raise ValueError("Unexpected Tempo posterior source hash")
        records["compute_cell_posterior.py"] = {"before_sha256": expected, "after_sha256": expected}
    return records


def write_native_prior(
    prior_rows: list[dict[str, float]], genes: list[str], directory: Path, reference_gene: str = "Arntl"
) -> tuple[Path, Path, float]:
    available = [row for row in prior_rows if row["gene"] in set(genes)]
    if len(available) < 3 or reference_gene not in {row["gene"] for row in available}:
        raise ValueError("Official Tempo liver prior is not represented on the gene axis")
    prior_path = directory / "clock_liver_acrophase_prior.csv"
    with prior_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["gene", "prior_acrophase_loc", "prior_acrophase_95_interval"],
        )
        writer.writeheader()
        for row in available:
            writer.writerow({
                "gene": row["gene"],
                "prior_acrophase_loc": row["phase_rad"],
                "prior_acrophase_95_interval": row["interval_rad"],
            })
    core_path = directory / "core_clock_genes.txt"
    core_path.write_text("\n".join(row["gene"] for row in available) + "\n", encoding="utf-8")
    reference_phase = next(row["phase_rad"] for row in available if row["gene"] == reference_gene)
    return prior_path, core_path, float(reference_phase)


def native_evidence(native: Path) -> dict[str, float | int | bool | str]:
    null_path = native / "evidence" / "null_log_evidence_vec.txt"
    fitted_path = native / "evidence" / "step_0_clock_evidence.txt"
    if not null_path.is_file() or not fitted_path.is_file():
        raise FileNotFoundError("Tempo did not emit its native evidence comparison")
    null = np.atleast_1d(np.loadtxt(null_path, dtype=np.float64))
    fitted = float(fitted_path.read_text(encoding="utf-8"))
    if not np.isfinite(null).all() or not math.isfinite(fitted):
        raise ValueError("Tempo evidence contains non-finite values")
    value = float((fitted - np.max(null)) / math.log(10.0))
    threshold = float(math.log10(1.5))
    posterior = native / "tempo_results" / "opt" / "cell_posterior.tsv"
    passed = value >= threshold and posterior.is_file()
    return {
        "log10_bayes_factor": value,
        "threshold": threshold,
        "passed": passed,
        "null_replicates": int(null.size),
        "null_operation": "permutation_of_complete_gene_columns",
        "optimal_posterior_present": posterior.is_file(),
    }


def read_posterior(path: Path, row_ids: np.ndarray) -> np.ndarray:
    import pandas as pd

    table = pd.read_csv(path, sep="\t", dtype={"barcode": str})
    if "barcode" not in table or table["barcode"].isna().any() or table["barcode"].duplicated().any():
        raise ValueError("Tempo posterior has an invalid barcode axis")
    table = table.set_index("barcode")
    expected = row_ids.astype(str)
    if set(expected) != set(table.index) or len(expected) != len(table):
        raise ValueError("Tempo posterior is not row aligned")
    bins = sorted(
        (name for name in table.columns if name.startswith("bin_")),
        key=lambda name: int(name.split("_")[1]),
    )
    if bins != [f"bin_{index}" for index in range(len(bins))] or len(bins) < 4:
        raise ValueError("Tempo posterior phase grid is invalid")
    probability = table.loc[expected, bins].to_numpy(dtype=np.float64)
    mass = probability.sum(axis=1, keepdims=True)
    if not np.isfinite(probability).all() or np.any(probability < 0) or np.any(mass <= 0):
        raise ValueError("Tempo posterior probability is invalid")
    probability /= mass
    grid = 2.0 * math.pi * np.arange(len(bins)) / len(bins)
    return np.arctan2(probability @ np.sin(grid), probability @ np.cos(grid)) % (2.0 * math.pi)


def run(args: argparse.Namespace) -> None:
    method_input = args.input.resolve(strict=True)
    gene_names = args.gene_names.resolve(strict=True)
    vendor = args.vendor.resolve(strict=True)
    output = require_new_directory(args.output)
    data = load_method_input(method_input)
    genes = load_gene_names(gene_names, data["x_rna"].shape[1])
    official_prior = vendor / "data" / "clock_liver_acrophase_prior.csv"
    prior_rows = load_tempo_liver_prior(official_prior)
    runtime = output / "runtime_vendor"
    runtime.mkdir()
    patch_records = patch_runtime(vendor, runtime, args.posterior_cell_batch_size)
    native_prior = output / "native_prior"
    native_prior.mkdir()
    prior_path, core_path, reference_phase = write_native_prior(prior_rows, genes, native_prior, args.reference_gene)
    sys.path.insert(0, str(runtime))
    import anndata
    import pandas as pd
    import torch
    from tempo import unsupervised_alg

    if args.posterior_cell_batch_size:
        from .tempo_memory import install
        install(args.posterior_cell_batch_size)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    adata = anndata.AnnData(
        X=np.asarray(data["x_rna_raw"], dtype=np.int32),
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
        reference_gene=args.reference_gene,
        use_noninformative_phase_prior=True,
        use_nb=True,
        est_mean_disp_relationship=True,
        vi_max_epochs=args.max_epochs,
        vi_print_epoch_loss=False,
        use_clock_input_only=False,
        use_clock_output_only=True,
        use_de_novo_cycler_detection=True,
        max_num_alg_steps=args.max_algorithm_steps,
        vi_batch_size=min(3000, len(data["row_id"])),
        num_phase_grid_points=args.phase_grid,
    )
    evidence = native_evidence(native)
    outputs: dict[str, dict[str, str]] = {}
    scientific_status = "NATIVE_REJECT"
    if evidence["passed"]:
        posterior = native / "tempo_results" / "opt" / "cell_posterior.tsv"
        relative = read_posterior(posterior, data["row_id"])
        absolute = (relative + reference_phase) % (2.0 * math.pi)
        raw_path = output / "native_relative_phase.csv"
        prediction_path = output / "predictions.csv"
        write_phase_table(raw_path, data["row_id"], relative, column="native_phase_rad")
        write_phase_table(prediction_path, data["row_id"], absolute)
        outputs = {
            "native_relative_phase.csv": {"sha256": sha256_file(raw_path)},
            "predictions.csv": {"sha256": sha256_file(prediction_path)},
            "native_posterior": {"path": str(posterior), "sha256": sha256_file(posterior)},
        }
        scientific_status = "NATIVE_ACCEPT"
    write_json(output / "method_manifest.json", {
        "schema_version": "stage1-official-rerun-method-1.0",
        "technical_status": "PASS",
        "scientific_status": scientific_status,
        "method": "Tempo",
        "implementation": "official_0.0.1.dev_numeric_argmin_patch",
        "truth_used": False,
        "input": {"path": str(method_input), "sha256": sha256_file(method_input)},
        "gene_names": {"path": str(gene_names), "sha256": sha256_file(gene_names)},
        "official_prior": {"path": str(official_prior), "sha256": sha256_file(official_prior)},
        "runtime_patch": patch_records,
        "memory_execution": {
            "posterior_cell_batch_size": args.posterior_cell_batch_size,
            "scope": "inference_only; optimization unchanged",
            "gene_samples_shared_across_cell_batches": True,
            "helper_sha256": sha256_file(Path(__file__).with_name("tempo_memory.py")) if args.posterior_cell_batch_size else None,
        },
        "native_evidence": evidence,
        "absolute_phase_rule": {"reference_gene": args.reference_gene, "added_phase_rad": reference_phase},
        "parameters": {
            "seed": args.seed,
            "max_epochs": args.max_epochs,
            "phase_grid": args.phase_grid,
            "max_algorithm_steps": args.max_algorithm_steps,
            "de_novo_cycler_detection": True,
        },
        "outputs": outputs,
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gene-names", required=True, type=Path)
    parser.add_argument("--vendor", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reference-gene", default="Arntl")
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--phase-grid", type=int, default=24)
    parser.add_argument("--max-algorithm-steps", type=int, default=3)
    parser.add_argument("--posterior-cell-batch-size", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
