"""reconstruct the new panel on the unchanged nested v3.1 cohorts."""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import COHORTS, now, read_json, record, write_json

def prepare(root, source, reference, original, candidate_table):
    if root.exists() and any((root / name).exists() for name in ("data", "results", "protocol.json")):
        raise FileExistsError(root)
    registration = pd.read_csv(source / "files.csv")
    name_column = "file" if "file" in registration else "filename"
    for item in registration.to_dict("records"):
        observed = record(source / item[name_column])
        if observed["md5"] != item["md5"]:
            raise ValueError("The registered raw export has changed")
    full_genes = (source / "gene_names.txt").read_text().splitlines()
    selection_path = Path(__file__).with_name("seed_selection.py")
    spec = importlib.util.spec_from_file_location("seed_panel_selection", selection_path)
    selection = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selection)
    candidates = selection.load_candidates(candidate_table)
    if len(candidates) != 104:
        raise ValueError("Expected the reviewed 104-candidate table")
    ranking = pd.read_csv(source / "full_gene_diagnostics.csv").sort_values(
        ["train_log_variance", "gene"], ascending=[False, True]).gene.tolist()
    validation = np.load(reference / "common/val_idx.npy", allow_pickle=False)
    metadata = pd.read_csv(source / "cell_metadata.csv")
    if not np.array_equal(metadata.cell_index, np.arange(20000)):
        raise ValueError("The full raw export does not use the registered cell order")
    rna = np.load(source / "rna_counts.npy", mmap_mode="r")
    atac = np.load(source / "atac_activity.npy", mmap_mode="r")
    library = np.load(source / "rna_library.npy", mmap_mode="r")
    root.mkdir(parents=True, exist_ok=True)
    (root / "common").mkdir(exist_ok=True)
    shutil.copy2(selection_path, root / "common/seed_selection.py")
    shutil.copy2(candidate_table, root / "common/candidates.tsv")
    shutil.copy2(reference / "protocol.json", root / "common/reference_protocol.json")
    shutil.copy2(source / "source_manifest.json", root / "common/raw_source_manifest.json")
    cohorts = []
    prior_ids = set()
    for cohort in COHORTS:
        old_dir = original / cohort
        original_manifest = read_json(old_dir / "input_manifest.json")
        for filename, identity in original_manifest["outputs"].items():
            if record(old_dir / filename)["sha256"] != identity["sha256"]:
                raise ValueError("An original cohort has changed")
        with np.load(old_dir / "method_input.npz", allow_pickle=False) as archive:
            old = {key: archive[key] for key in archive.files}
        with np.load(old_dir / "evaluation_truth.npz", allow_pickle=False) as truth:
            ids = old["row_id"].astype(str)
            if not np.array_equal(ids, truth["row_id"]) or not prior_ids.issubset(set(ids)):
                raise ValueError("The original nested cell identities differ")
            positions = np.array([int(row.removeprefix("v31_val_")) for row in ids])
            if any(row != f"v31_val_{position:05d}" for row, position in zip(ids, positions)):
                raise ValueError("Unrecognized original row identifiers")
            rows = validation[positions]
            meta = metadata.iloc[rows]
            phase_error = float(np.max(np.abs(meta.true_phase_rad.to_numpy() - truth["theta_true"])))
            if phase_error > 3e-7 or not np.array_equal(meta.cell_type, truth["cell_type_id"]) or not np.array_equal(meta.sample_id.to_numpy()*4, truth["sample_zt"]):
                raise ValueError("The source rows do not match the original evaluation truth")
            sample_zt = truth["sample_zt"].copy()
        prior_ids = set(ids)
        rng = np.random.default_rng(42)
        train_indices, val_indices = [], []
        for ct in sorted(np.unique(old["cell_type_id"])):
            indices = rng.permutation(np.where(old["cell_type_id"] == ct)[0])
            n_val = min(max(1, int(len(indices)*0.5)), len(indices)-1)
            val_indices.extend(indices[:n_val].tolist())
            train_indices.extend(indices[n_val:].tolist())
        train_indices, val_indices = np.asarray(train_indices), np.asarray(val_indices)
        full_train_mask = np.zeros(len(metadata), dtype=bool)
        full_train_mask[rows[train_indices]] = True
        decisions = selection.seed_diagnostics(rna, full_genes, full_train_mask, candidates)
        decisions["selected"] = decisions.eligible & (decisions.train_detection_fraction >= 0.01)
        seeds = decisions.loc[decisions.selected, "matched_gene"].tolist()
        panel = seeds + [gene for gene in ranking if gene not in set(seeds)][:2000-len(seeds)]
        if not seeds or len(panel) != 2000 or len(set(panel)) != 2000:
            raise ValueError("Invalid threshold-selected feature panel")
        missing = sorted(set(panel) - set(full_genes))
        if missing:
            raise ValueError(f"The compact raw export lacks selected genes: {missing}")
        columns = np.array([full_genes.index(gene) for gene in panel])
        raw = np.asarray(rna[np.ix_(rows, columns)], dtype=np.float32)
        activity = np.asarray(atac[np.ix_(rows, columns)], dtype=np.float64)
        if (not np.isfinite(raw).all() or (raw < 0).any() or not np.equal(raw, np.floor(raw)).all()
                or not np.isfinite(activity).all() or (activity < 0).any()):
            raise ValueError("Invalid registered raw RNA or ATAC activity")
        old_genes = (old_dir / "gene_names.txt").read_text().splitlines()
        shared = sorted(set(old_genes).intersection(panel))
        old_columns = np.array([old_genes.index(gene) for gene in shared])
        new_columns = np.array([panel.index(gene) for gene in shared])
        if not np.array_equal(raw[:, new_columns], old["x_rna_raw"][:, old_columns]):
            raise ValueError("The raw RNA counts differ from the original cohort")
        old_reconstructed = np.log1p(1e4 * old["x_rna_raw"].astype(np.float64) / np.maximum(old["x_rna_raw"].sum(axis=1), 1)[:, None]).astype(np.float32)
        original_normalization_error = float(np.max(np.abs(old_reconstructed - old["x_rna"])))
        if original_normalization_error > 3e-6:
            raise ValueError("The original scale-benchmark RNA normalization was not reproduced")
        normalized_rna = np.log1p(1e4 * raw.astype(np.float64) / np.maximum(raw.sum(axis=1), 1)[:, None]).astype(np.float32)
        discrepancy = float(np.max(np.abs(normalized_rna[:, new_columns] - old["x_rna"][:, old_columns])))
        normalized_atac = np.log1p(1e4 * activity / np.maximum(activity.sum(axis=1), 1)[:, None]).astype(np.float32)
        destination = root / "data" / cohort
        destination.mkdir(parents=True)
        decisions.to_csv(destination / "seed_selection.csv", index=False)
        (destination / "seed_genes.txt").write_text("\n".join(seeds) + "\n", encoding="utf-8")
        (destination / "gene_names.txt").write_text("\n".join(panel) + "\n", encoding="utf-8")
        np.save(destination / "train_idx.npy", train_indices)
        np.save(destination / "val_idx.npy", val_indices)
        np.savez_compressed(destination / "method_input.npz", row_id=ids, cell_type_id=old["cell_type_id"],
                            condition_id=old["condition_id"], x_rna_raw=raw,
                            x_rna=normalized_rna, x_atac=normalized_atac)
        shutil.copy2(old_dir / "evaluation_truth.npz", destination / "evaluation_truth.npz")
        training = destination / "clockvae_input"
        training.mkdir()
        arrays = dict(x_rna=normalized_rna, x_atac=normalized_atac, x_rna_raw=raw,
                      theta_true=np.zeros(len(rows), dtype=np.float32),
                      ct_labels=old["cell_type_id"], condition_ids=old["condition_id"],
                      sample_ids=np.searchsorted(np.arange(0, 24, 4), sample_zt),
                      sample_zt=np.arange(0, 24, 4, dtype=np.float32),
                      n_marker=np.array([len(seeds)]), n_hvg=np.array([2000-len(seeds)]), n_celltypes=np.array([4]))
        for name, value in arrays.items():
            np.save(training / f"{name}.npy", value)
        shutil.copy2(destination / "gene_names.txt", training / "gene_names.txt")
        mapping = pd.DataFrame({"row_id": ids, "full_cell_index": rows, "cell_type_id": old["cell_type_id"], "sample_zt_h": sample_zt})
        mapping.to_csv(destination / "cell_mapping.csv", index=False)
        coverage = []
        for ct in [-1, 0, 1, 2, 3]:
            values = raw if ct == -1 else raw[old["cell_type_id"] == ct]
            for index, gene in enumerate(seeds):
                coverage.append(dict(cohort=cohort, cells=len(rows), cell_type="all" if ct == -1 else f"CT{ct+1}",
                                     gene=gene, detection_rate=float((values[:, index] > 0).mean())))
        coverage = pd.DataFrame(coverage)
        coverage.to_csv(destination / "seed_coverage.csv", index=False)
        zero_seeds = coverage.loc[(coverage.cell_type == "all") & (coverage.detection_rate == 0), "gene"].tolist()
        manifest = {"status": "INPUT_RECONSTRUCTED_PENDING_VISUAL_REVIEW", "cohort": cohort,
                    "cells": len(rows), "features": 2000, "seed_count": len(seeds),
                    "seed_detection_threshold": 0.01, "seed_selection_cells": len(train_indices),
                    "seed_selection_uses_validation_cells": False,
                    "zero_detection_seeds": zero_seeds, "rna_normalization_shared_max_error": discrepancy,
                    "rna_normalization": "Original scale-benchmark rule: log1p(10000 * selected raw counts / selected-2000-feature library)",
                    "original_rna_normalization_reconstruction_max_error": original_normalization_error,
                    "source_phase_match_max_error": phase_error, "original_input": record(old_dir / "input_manifest.json"),
                    "truth_byte_identical": record(destination / "evaluation_truth.npz")["sha256"] == record(old_dir / "evaluation_truth.npz")["sha256"],
                    "outputs": {path.name: record(path) for path in destination.iterdir() if path.is_file()},
                    "training_files": {path.name: record(path) for path in training.iterdir()}}
        write_json(destination / "input_manifest.json", manifest)
        cohorts.append({"cohort": cohort, "cells": len(rows), "seed_count": len(seeds), "zero_detection_seeds": zero_seeds,
                        "input_manifest": record(destination / "input_manifest.json")})
    protocol = {"status": "PREPARED_PENDING_PREFLIGHT", "created_at": now(),
                "author_authorized_methods": ["ClockVAE", "Tempo", "Cyclum", "CYCLOPS"],
                "cohorts": cohorts, "candidate_table": record(root / "common/candidates.tsv"),
                "seed_rule": "Per-scale training-cell raw RNA detection >=1%; no fixed seed count",
                "background_rule": "Frozen full-20000-gene variance ranking from the original disjoint training cohort; exclude selected seeds only",
                "background_ranking_repeated": False, "panel_selection_uses_evaluation_truth": False,
                "normalization": "Preserve original cell-scale benchmark: each modality uses its selected-feature row sum, followed by log1p; no rounding of ATAC activity",
                "raw_source": [record(path) for path in sorted(source.iterdir()) if path.is_file()],
                "loss_contract": read_json(reference / "protocol.json")["loss_contract"],
                "clockvae_seed": 42, "comparator_seed": 2026,
                "clockvae_internal_split": "original per-cohort CT-stratified 50% validation, seed42",
                "evaluation_scope": "all cells in each original input cohort; transductive; not an independent test set",
                "supervision": {"ClockVAE": "RNA+ATAC; sample-ZT regularization 0.3", "comparators": "RNA; native official priors; no sample ZT"},
                "native_rejection": "Keep native rejection and do not manufacture accepted predictions",
                "small_cohort_detection_resolution": "The 1% threshold may equal one detected training cell at small N; disclose counts, do not add a post-hoc gate",
                "candidate_only": True, "final_decision": "HOLD_FOR_AUTHOR_DECISION"}
    write_json(root / "protocol.json", protocol)
    print({"status": "INPUTS_PREPARED", "cohorts": cohorts})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "source", "reference", "original", "candidate-table"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.source, args.reference, args.original, args.candidate_table)
