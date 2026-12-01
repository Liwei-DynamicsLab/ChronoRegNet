"""Prepare all-eligible-gene liver observations for the selected Stage2 workflow.

This script performs deterministic input construction only.  It never fits a
Stage2 model.  By default it refuses to overwrite an existing output directory;
the explicit resume mode only accepts the exact observation-only checkpoint
written before the independently built skeleton was available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


from chronoregnet.circagrn import prepare_metadata, prepare_observation_blockwise

ELIGIBLE_CELL_TYPES = (
    "Endothelial",
    "Fibroblasts",
    "Hep.CV",
    "Hep.PV",
    "Kupffer cells",
)
EXCLUDED_CELL_TYPES = ("Cholangiocytes", "Lymphocytes")


def sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, object]:
    return {
        "path": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def load_reusable_observation(output: Path, args: argparse.Namespace) -> dict[str, object]:
    allowed_entries = {
        "observation",
        "observation_prepare.log",
        "OBSERVATION_READY.json",
        "RUNNING.json",
    }
    observed_entries = {path.name for path in output.iterdir()}
    unexpected = sorted(observed_entries - allowed_entries)
    missing_entries = sorted({"observation", "OBSERVATION_READY.json", "RUNNING.json"} - observed_entries)
    if unexpected or missing_entries:
        raise RuntimeError(
            "resume checkpoint is not the exact observation-only state: "
            f"unexpected={unexpected}, missing={missing_entries}"
        )

    running = json.loads((output / "RUNNING.json").read_text(encoding="utf-8"))
    if (
        running.get("status") != "OBSERVATION_READY_WAITING_SKELETON"
        or running.get("stage2_model_launched") is not False
        or running.get("rna_axis_genes") != 16437
    ):
        raise RuntimeError("RUNNING.json is not the accepted observation-only checkpoint")

    ready = json.loads((output / "OBSERVATION_READY.json").read_text(encoding="utf-8"))
    expected_parameters = {
        "low_pct": args.low_pct,
        "high_pct": args.high_pct,
        "jitter_sigma": args.jitter_sigma,
        "seed": args.seed,
        "row_chunk_size": args.row_chunk_size,
    }
    ready_shape = ready.get("shape")
    if (
        ready.get("status") != "PASS_OBSERVATION_READY_WAITING_SKELETON"
        or ready.get("stage2_model_launched") is not False
        or not isinstance(ready_shape, list)
        or len(ready_shape) != 2
        or int(ready_shape[0]) <= 0
        or int(ready_shape[1]) != 16437
        or ready.get("parameters") != expected_parameters
    ):
        raise RuntimeError("OBSERVATION_READY.json differs from the requested frozen parameters")

    observation_dir = output / "observation"
    fixed_files = {
        "expression": observation_dir / "expr_final.npy",
        "log_library_size": observation_dir / "log_library_size.npy",
        "keep_mask": observation_dir / "keep_mask.npy",
    }
    for name, path in fixed_files.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        record = ready.get("files", {}).get(name, {})
        if record.get("sha256") != sha256(path):
            raise RuntimeError(f"reusable observation hash mismatch: {name}")
        if "size_bytes" in record and int(record["size_bytes"]) != path.stat().st_size:
            raise RuntimeError(f"reusable observation size mismatch: {name}")

    manifest_path = observation_dir / "observation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("parameters") != expected_parameters:
        raise RuntimeError("observation manifest parameters differ from the frozen checkpoint")
    if manifest.get("n_input") != int(ready_shape[0]) or manifest.get("n_output") != int(ready_shape[0]):
        raise RuntimeError("observation manifest row count differs from the frozen checkpoint")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knn_dir", type=Path, required=True)
    parser.add_argument("--skeleton", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--low_pct", type=float, default=0.0)
    parser.add_argument("--high_pct", type=float, default=100.0)
    parser.add_argument("--jitter_sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--row_chunk_size", type=int, default=64)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--resume_observation",
        action="store_true",
        help="reuse only an exact OBSERVATION_READY_WAITING_SKELETON checkpoint",
    )
    args = parser.parse_args()
    if (args.low_pct, args.high_pct, args.jitter_sigma, args.seed, args.row_chunk_size) != (0., 100., .1, 2026, 64):
        parser.error("The selected reproduction fixes percentiles 0/100, jitter 0.1, seed 2026 and chunk size 64")

    knn_dir = args.knn_dir.resolve()
    skeleton = args.skeleton.resolve()
    output = args.output_dir.resolve()
    resume_observation = output.exists() and args.resume_observation
    if output.exists() and not resume_observation:
        raise RuntimeError(f"refusing to overwrite existing output: {output}")

    required = {
        "pooled_counts": knn_dir / "rna_counts_pooled.npy",
        "metadata": knn_dir / "cell_metadata.csv",
        "gene_names_text": knn_dir / "gene_names.txt",
        "cell_ids_text": knn_dir / "cell_ids.txt",
        "phase": knn_dir / "stage1_phases_pooled.npy",
        "phase_kappa": knn_dir / "stage1_kappa_pooled.npy",
        "knn_acceptance": knn_dir / "KNN_ACCEPTANCE.json",
        "pooling_manifest": knn_dir / "pooling_manifest.json",
        "skeleton": skeleton,
        "skeleton_completion": skeleton.parent / "COMPLETED.json",
        "skeleton_gene_names": skeleton.parent / "gene_names.txt",
        "skeleton_tf_names": skeleton.parent / "tf_names.txt",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing required input(s): " + ", ".join(missing))

    acceptance = json.loads(required["knn_acceptance"].read_text(encoding="utf-8"))
    if acceptance.get("status") != "PASS" or acceptance.get("stage2_launched") is not False:
        raise RuntimeError("KNN acceptance is not a closed PASS with Stage2 unlaunched")
    observed_eligible = tuple(acceptance["complete_six_zt_primary_cell_types"])
    if set(observed_eligible) != set(ELIGIBLE_CELL_TYPES):
        raise RuntimeError(f"eligible-cell-type contract drift: {observed_eligible}")
    pooling_manifest = json.loads(required["pooling_manifest"].read_text(encoding="utf-8"))
    if pooling_manifest.get("counts", {}).get("final_eligible_genes") != 16437:
        raise RuntimeError("all-eligible-gene count is not the frozen 16,437-gene axis")
    parameters = pooling_manifest.get("parameters", {})
    if parameters.get("hvg_ranking_used") is not False or parameters.get("feature_count_cap_used") is not False:
        raise RuntimeError("Stage2 RNA axis was restricted by HVG ranking or a feature cap")
    skeleton_completion = json.loads(required["skeleton_completion"].read_text(encoding="utf-8"))
    if skeleton_completion.get("status") != "PASS":
        raise RuntimeError("all-gene skeleton is not an accepted PASS")

    if not args.run:
        counts = np.load(required["pooled_counts"], mmap_mode="r")
        if counts.shape != (20753, 16437):
            raise ValueError("Selected pooled matrix dimensions differ")
        genes = required["gene_names_text"].read_text(encoding="utf-8").splitlines()
        if genes != required["skeleton_gene_names"].read_text(encoding="utf-8").splitlines():
            raise ValueError("Pooled counts and skeleton gene orders differ")
        print(json.dumps({"status":"STAGE2_PREPARATION_INPUT_CHECKS_PASS", "model_executed":False,
                          "inputs":{name:file_record(path) for name,path in required.items()}}, indent=2))
        return 0

    if not output.exists():
        output.mkdir(parents=True)
    observation_dir = output / "observation"
    metadata_dir = output / "metadata"
    if resume_observation:
        observation = load_reusable_observation(output, args)
    else:
        observation = prepare_observation_blockwise.prepare(
            pooled_counts=required["pooled_counts"],
            out_dir=observation_dir,
            low_pct=args.low_pct,
            high_pct=args.high_pct,
            jitter_sigma=args.jitter_sigma,
            seed=args.seed,
            row_chunk_size=args.row_chunk_size,
        )
    metadata_manifest = prepare_metadata.prepare(
        pooled_counts=required["pooled_counts"],
        metadata_csv=required["metadata"],
        keep_mask=observation_dir / "keep_mask.npy",
        out_dir=metadata_dir,
        cell_type_col="celltype",
        batch_col="group",
        condition_col="condition",
        row_chunk_size=256,
    )

    keep = np.load(observation_dir / "keep_mask.npy").astype(bool).reshape(-1)
    phase_all = np.load(required["phase"]).astype(np.float64).reshape(-1)
    kappa_all = np.load(required["phase_kappa"]).astype(np.float64).reshape(-1)
    metadata = pd.read_csv(required["metadata"])
    counts = np.load(required["pooled_counts"], mmap_mode="r")
    if not (len(keep) == len(phase_all) == len(kappa_all) == len(metadata) == len(counts)):
        raise RuntimeError("raw KNN axes do not align")
    if not np.isfinite(phase_all).all() or not np.isfinite(kappa_all).all():
        raise RuntimeError("phase or kappa contains non-finite values")
    if np.any(phase_all < 0) or np.any(phase_all >= 2 * np.pi) or np.any(kappa_all < 0):
        raise RuntimeError("phase/kappa bounds fail")

    genes = np.asarray(
        [line.strip() for line in required["gene_names_text"].read_text(encoding="utf-8").splitlines() if line.strip()],
        dtype=str,
    )
    cell_ids = np.asarray(
        [line.strip() for line in required["cell_ids_text"].read_text(encoding="utf-8").splitlines() if line.strip()],
        dtype=str,
    )
    if len(genes) != counts.shape[1] or len(cell_ids) != counts.shape[0]:
        raise RuntimeError("text axes do not match pooled-count matrix")
    if len(set(genes)) != len(genes) or len(set(cell_ids)) != len(cell_ids):
        raise RuntimeError("gene or cell axis contains duplicates")

    skeleton_genes = np.asarray([
        line.strip() for line in required["skeleton_gene_names"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ], dtype=str)
    skeleton_tfs = np.asarray([
        line.strip() for line in required["skeleton_tf_names"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ], dtype=str)
    if not np.array_equal(genes, skeleton_genes):
        raise RuntimeError("pooled RNA and skeleton gene axes are not exactly identical and ordered")
    with np.load(skeleton, allow_pickle=False) as payload:
        if not np.array_equal(payload["gene_names"].astype(str), genes):
            raise RuntimeError("integrated skeleton gene axis differs from pooled RNA")
        if not np.array_equal(payload["tf_names"].astype(str), skeleton_tfs):
            raise RuntimeError("integrated skeleton TF axis differs from tf_names.txt")
        raw_shape = tuple(int(value) for value in payload["A_kg_raw_shape"])
        top20_shape = tuple(int(value) for value in payload["tfgb_top20_shape"])
        raw_edge_count = int(len(payload["A_kg_raw_data"]))
        candidate_edge_count = int(len(payload["tfgb_top20_data"]))
        candidate_target_counts = np.bincount(
            payload["tfgb_top20_indices"].astype(np.int64), minlength=len(genes)
        )
    expected_shape = (len(skeleton_tfs), len(genes))
    if raw_shape != expected_shape or top20_shape != expected_shape:
        raise RuntimeError(f"skeleton matrix shape mismatch: raw={raw_shape}, top20={top20_shape}")
    if candidate_target_counts.max(initial=0) > 20:
        raise RuntimeError("candidate skeleton contains more than Top20 TFs for a target")
    if not {"Clock", "Arntl"}.issubset(set(skeleton_tfs)):
        raise RuntimeError("Clock or Arntl is absent from the rebuilt TF axis")
    if {"Cry1", "Cry2"} & set(skeleton_tfs):
        raise RuntimeError("frozen TF-prior boundary drift: Cry1/Cry2 unexpectedly became regulatory TFs")

    derived = {
        "gene_names": output / "gene_names.npy",
        "phase": output / "phase_radians.npy",
        "phase_kappa": output / "phase_kappa.npy",
        "cell_ids": output / "cell_ids.npy",
        "sample_zt_hours": output / "sample_zt_hours.npy",
        "cell_type": output / "cell_type.npy",
        "condition": output / "condition.npy",
        "batch": output / "batch.npy",
    }
    np.save(derived["gene_names"], genes)
    np.save(derived["phase"], phase_all[keep].astype(np.float32))
    np.save(derived["phase_kappa"], kappa_all[keep].astype(np.float32))
    np.save(derived["cell_ids"], cell_ids[keep])
    np.save(derived["sample_zt_hours"], metadata.loc[keep, "ZT_num"].to_numpy(dtype=np.float32))
    np.save(derived["cell_type"], metadata.loc[keep, "celltype"].astype(str).to_numpy(dtype=str))
    np.save(derived["condition"], metadata.loc[keep, "condition"].astype(str).to_numpy(dtype=str))
    np.save(derived["batch"], metadata.loc[keep, "group"].astype(str).to_numpy(dtype=str))
    shutil.copy2(skeleton, output / "skeleton_integrated.npz")

    final_files = {
        "rna_expression": observation_dir / "expr_final.npy",
        "log_library_size": observation_dir / "log_library_size.npy",
        "keep_mask": observation_dir / "keep_mask.npy",
        **derived,
        "skeleton": output / "skeleton_integrated.npz",
    }
    n_kept = int(keep.sum())
    expression = np.load(final_files["rna_expression"], mmap_mode="r")
    if expression.shape != (n_kept, len(genes)):
        raise RuntimeError(f"prepared expression shape mismatch: {expression.shape}")
    for name in ("log_library_size", "cell_type", "condition", "batch", "phase", "phase_kappa", "cell_ids", "sample_zt_hours"):
        if len(np.load(final_files[name], allow_pickle=True).reshape(-1)) != n_kept:
            raise RuntimeError(f"prepared row axis mismatch: {name}")

    kept_table = metadata.loc[keep, ["celltype", "ZT_num", "condition", "group"]].copy()
    coverage = (
        kept_table.groupby(["celltype", "ZT_num"], observed=False)
        .size()
        .rename("n_profiles")
        .reset_index()
        .sort_values(["celltype", "ZT_num"])
    )
    coverage_path = output / "cell_type_zt_coverage.csv"
    coverage.to_csv(coverage_path, index=False)
    kept_types = set(kept_table["celltype"].astype(str))
    if any(cell_type not in kept_types for cell_type in ELIGIBLE_CELL_TYPES):
        raise RuntimeError("an eligible cell type vanished during library filtering")
    if set(kept_table["condition"].astype(str)) != {"WT"}:
        raise RuntimeError("condition contract must remain WT only")

    source_records = {name: file_record(path) for name, path in required.items()}
    output_records = {name: file_record(path) for name, path in final_files.items()}
    output_records["coverage"] = file_record(coverage_path)
    selection_contract = {
        "schema_version": "1.0",
        "status": "PASS",
        "eligible_cell_types_in_run_order": list(ELIGIBLE_CELL_TYPES),
        "coverage_excluded_cell_types": list(EXCLUDED_CELL_TYPES),
        "condition": "WT",
        "batch_semantics": "registered sample labels WT1-WT6 from metadata column group",
        "sample_zt_semantics": "retained for downstream stratified biological figures; not used as phase ground truth",
        "ground_truth_available": False,
        "ground_truth_metrics_allowed": False,
        "clock_tf_boundary": {
            "Clock": "expression_and_regulatory_activity_estimable",
            "Arntl_BMAL1": "expression_and_regulatory_activity_estimable",
            "Cry1": "expression_only_regulatory_activity_NA",
            "Cry2": "expression_only_regulatory_activity_NA",
        },
    }
    selection_path = output / "stage2_selection_contract.json"
    selection_path.write_text(json.dumps(selection_contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "1.0",
        "artifact": "real_liver_all_eligible_gene_stage2_fixed_input",
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution": "registered_local_environment",
        "model_execution": False,
        "stage2_launched": False,
        "n_input_profiles": int(len(keep)),
        "n_kept_profiles": n_kept,
        "n_genes": int(len(genes)),
        "n_tfs": int(len(skeleton_tfs)),
        "n_raw_candidate_edges": raw_edge_count,
        "n_top20_candidate_edges": candidate_edge_count,
        "parameters": {
            "library_filter_percentiles": [args.low_pct, args.high_pct],
            "observation": "log1p pooled raw-count sum plus one fixed Gaussian jitter draw without clipping",
            "jitter_sigma": args.jitter_sigma,
            "jitter_seed": args.seed,
            "phase_unit": "radians",
            "candidate_prior": "A_kg_raw",
            "candidate_top_k": 20,
            "stage2_gene_selection": "detected in >=10 registered WT cells, canonical mm10 TSS, and >=1 real liver peak within +/-500 kb",
            "hvg_ranking_used": False,
            "feature_count_cap_used": False,
            "observation_row_chunk_size": args.row_chunk_size,
            "observation_reused_from_partial_checkpoint": resume_observation,
        },
        "eligible_cell_types_in_run_order": list(ELIGIBLE_CELL_TYPES),
        "coverage_excluded_cell_types": list(EXCLUDED_CELL_TYPES),
        "source_files": source_records,
        "output_files": output_records,
        "canonical_preparation": {
            "prepare_observation": file_record(Path(prepare_observation_blockwise.__file__).resolve()),
            "prepare_metadata": file_record(Path(prepare_metadata.__file__).resolve()),
            "operator": file_record(Path(__file__).resolve()),
        },
        "canonical_manifests": {
            "observation": observation,
            "metadata": metadata_manifest,
            "selection_contract": file_record(selection_path),
        },
        "next_allowed_action": "Review numeric and visual evidence, then check the selected Stage2 launch configuration",
    }
    manifest_path = output / "INPUT_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    completion_path = output / "COMPLETED.json"
    completion_path.write_text(json.dumps({
        "schema_version": "1.0",
        "status": "INPUT_READY_PENDING_VISUAL_REVIEW_AND_PREFLIGHT",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_execution": False,
        "stage2_launched": False,
        "input_manifest": file_record(manifest_path),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    running_path = output / "RUNNING.json"
    if resume_observation and running_path.is_file():
        archive_path = output / "OBSERVATION_PHASE_STATE_ARCHIVE.json"
        if archive_path.exists():
            raise RuntimeError(f"refusing to overwrite checkpoint archive: {archive_path}")
        running_path.replace(archive_path)
    print(json.dumps({"status": "PASS", "output": str(output), "n_kept": n_kept, "manifest": file_record(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
