"""Exercise phase training, posterior pooling and GRN inference on invented inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from generate import file_record, generate

import chronoregnet
import numpy as np
import pandas as pd


def run(output: Path, seed: int = 42, *, rna_only: bool = False) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    generate(output / "data", seed, rna_only=rna_only)
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MPLBACKEND="Agg", PYTHONUTF8="1")
    if any(name.startswith("ABLATION_") for name in environment):
        raise RuntimeError("Run the example without ABLATION_* environment overrides")
    commands = []

    def command(name, arguments):
        command_line = [sys.executable, "-m", "chronoregnet", *map(str, arguments)]
        commands.append({"name": name, "command": command_line})
        (output / "commands.json").write_text(json.dumps(commands, indent=2), encoding="utf-8")
        print(f"{name}: starting", flush=True)
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command_line, cwd=output, env=environment,
                                    stdout=log, stderr=subprocess.STDOUT, check=False)
        commands[-1]["returncode"] = result.returncode
        (output / "commands.json").write_text(json.dumps(commands, indent=2), encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect {output / (name + '.log')}")
        print(f"{name}: completed", flush=True)

    modality = ["--rna-only"] if rna_only else []
    command("train", ["phase", "train", "--data_dir", "data", "--run_dir", "phase",
                      "--device", "cpu", "--epochs", "2", "--batch-size", "8",
                      "--hidden-dims", "16", "8", "--kl-warmup-epochs", "0", "--seed", seed, *modality])
    command("training_plot", ["plot", "history", "--input", "phase/training_history.csv",
                              "--output-dir", "phase/visualization", "--seed", seed])
    command("infer", ["phase", "infer", "--ckpt", "phase/checkpoints/best_model.pt",
                      "--data_dir", "data", "--cell_metadata", "data/cell_metadata.csv",
                      "--out", "inference", "--device", "cpu", *modality])
    phase = np.mod(np.load(output / "inference/stage1_phases.npy").astype(np.float64), 2 * np.pi)
    truth = np.load(output / "data/theta_true.npy")
    pd.DataFrame({"cell_id": np.load(output / "data/cell_ids.npy"),
                  "predicted_phase_h": phase * 24 / (2 * np.pi),
                  "reference_phase_h": truth * 24 / (2 * np.pi)}).to_csv(output / "phase_pairs.csv", index=False)
    command("phase_plot", ["plot", "phase", "--input", "phase_pairs.csv",
                           "--output-dir", "inference/visualization", "--seed", seed])
    command("pool", ["pool", "--stage1_dir", "inference", "--rna_h5ad", "data/rna_counts.h5ad",
                     "--output_dir", "pooling", "--k", "2"])
    command("observe", ["prepare", "observation", "--pooled_counts", "pooling/rna_counts_pooled.npy",
                        "--out_dir", "observation", "--low_pct", "0", "--high_pct", "100", "--seed", seed])
    handoff = output / "handoff"
    handoff.mkdir()
    shutil.copyfile(output / "pooling/knn_neighbor_idx_sum.npy", handoff / "knn_neighbor_idx.npy")
    paths = {
        "rna_expression": "observation/expr_final.npy", "gene_names": "data/gene_names.npy",
        "phase": "pooling/stage1_phases_pooled.npy", "phase_kappa": "pooling/stage1_kappa_pooled.npy",
        "cell_type": "data/cell_type.npy", "condition": "data/condition.npy",
        "log_library_size": "observation/log_library_size.npy", "keep_mask": "observation/keep_mask.npy",
        "skeleton": "data/toy_skeleton.npz", "cell_ids": "inference/cell_ids.npy",
    }
    records = {Path(path).name: file_record(output / path) for path in paths.values()}
    records["knn_neighbor_idx.npy"] = file_record(handoff / "knn_neighbor_idx.npy")
    (handoff / "manifest.json").write_text(json.dumps({"status": "PASS", "scope": "File integrity and cell-axis handoff only",
                                                      "files": records}, indent=2), encoding="utf-8")
    grn = [argument for name, path in paths.items() for argument in (f"--{name}", path)]
    grn += ["--transfer_manifest", "handoff/manifest.json", "--device", "cpu", "--candidate_top_k", "2",
            "--ot_anchors", "4", "--ot_empty_source_policy", "skip_record", "--ot_epsilon", "0.5", "--ot_max_iter", "10000",
            "--min_phase_gap", "0.000001", "--max_phase_gap", "6.28318"]
    command("grn_check", ["grn", "check", *grn, "--report", "grn_preflight.json"])
    command("grn_fit", ["grn", "fit", *grn, "--output_root", "grn", "--epochs", "2",
                        "--allow_smoke_epochs", "--batch_size", "32", "--gene_chunk_size", "8",
                        "--pca_components", "2", "--pca_max_features", "16", "--seed", seed])
    manifest = json.loads((output / "grn/manifest.json").read_text())
    if manifest["status"] != "complete" or len(manifest["units"]) != 4:
        raise RuntimeError("Expected four completed GRN inference units")
    for unit in manifest["units"]:
        unit_dir = Path(unit["directory"])
        if not unit_dir.is_absolute():
            unit_dir = output / unit_dir
        name = unit["cell_type"]
        history = pd.read_json(unit_dir / "module_b/history.json")
        history.to_csv(unit_dir / "module_b/history.csv", index=False)
        command(f"grn_plot_{name}", ["plot", "history", "--input", str(unit_dir / "module_b/history.csv"),
                "--columns", "global_transition_nll", "--output-dir", str(unit_dir / "module_b/visualization"), "--seed", seed])
        command(f"export_{name}", ["grn", "export", "--parameters", str(unit_dir / "module_b/sde_parameters.npz"),
                "--skeleton", "data/toy_skeleton.npz", "--unit_metadata", str(unit_dir / "input/unit_metadata.json"),
                "--output_dir", f"exports/{name}", "--sparsity_rates", "0.02", "--curve_sparsity_rate", "0.02"])
    package = Path(chronoregnet.__file__).resolve().parent
    final = {"status": "SMOKE_COMPLETE_PENDING_VISUAL_REVIEW", "seed": seed,
             "modalities": ["RNA"] if rna_only else ["RNA", "ATAC"],
             "scope": "CPU software execution only; two-epoch fits do not establish scientific accuracy.",
             "phase_source": "ClockVAE fitted posterior, then within-cell-type and condition moment pooling",
             "toy_overrides": {"epochs": 2, "hidden_dims": [16, 8], "kl_warmup_epochs": 0,
                               "pool_k": 2, "grn_genes": 16, "candidate_top_k": 2,
                               "library_percentiles": [0, 100], "ot_anchors": 4, "ot_max_iter": 10000,
                               "phase_gap_rad": [0.000001, 6.28318], "ot_empty_source_policy": "skip_record"},
             "code": {path.relative_to(package).as_posix(): file_record(path) for path in sorted(package.rglob("*.py"))},
             "runner": file_record(Path(__file__)),
             "files": {path.relative_to(output).as_posix(): file_record(path) for path in sorted(output.rglob("*")) if path.is_file()}}
    (output / "example_manifest.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"Software smoke complete. Review visual evidence under {output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing directories are refused")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rna-only", action="store_true", help="Train and infer without ATAC input files")
    arguments = parser.parse_args()
    run(arguments.output, arguments.seed, rna_only=arguments.rna_only)
