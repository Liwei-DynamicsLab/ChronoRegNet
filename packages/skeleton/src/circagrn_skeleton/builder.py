"""End-to-end candidate skeleton construction and validation."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from chronoregnet_runtime.execution import guarded_stage, mark_started

from .config import SkeletonConfig, load_config
from .providers import PriorEvidence, build_prior
from .real_liver import BuildContext, build_context
from .util import atomic_json, csr_payload, file_record, save_axis, sha256_file, validate_nonnegative
from .visualization import create_visual_bundle


def within_tf_percentile(matrix: sp.csr_matrix) -> sp.csr_matrix:
    normalized = matrix.copy().tocsr().astype(np.float32)
    for row in range(normalized.shape[0]):
        start, end = normalized.indptr[row:row + 2]
        if end <= start:
            continue
        values = normalized.data[start:end]
        ordered = np.sort(values)
        normalized.data[start:end] = (
            np.searchsorted(ordered, values, side="right") / len(values)
        ).astype(np.float32)
    return normalized


def remove_self_loops(matrix: sp.csr_matrix, tf_names: np.ndarray, gene_names: np.ndarray) -> sp.csr_matrix:
    coo = matrix.tocoo()
    target_index = {str(name): index for index, name in enumerate(gene_names)}
    keep = np.fromiter(
        (target_index.get(str(tf_names[row]), -1) != col for row, col in zip(coo.row, coo.col)),
        dtype=bool,
        count=coo.nnz,
    )
    result = sp.coo_matrix(
        (coo.data[keep], (coo.row[keep], coo.col[keep])), shape=matrix.shape
    ).tocsr()
    result.sum_duplicates()
    result.eliminate_zeros()
    return result


def top_k_per_target(mask: sp.csr_matrix, prior: sp.csr_matrix, top_k: int) -> sp.csr_matrix:
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    mask_csc = mask.tocsc()
    prior_csc = prior.tocsc()
    if (mask_csc.shape != prior_csc.shape
            or not np.array_equal(mask_csc.indptr, prior_csc.indptr)
            or not np.array_equal(mask_csc.indices, prior_csc.indices)):
        raise ValueError("mask and prior must have identical sparse support")
    rows: list[int] = []
    cols: list[int] = []
    for target in range(mask.shape[1]):
        start, end = mask_csc.indptr[target:target + 2]
        regulators = mask_csc.indices[start:end]
        scores = prior_csc.data[start:end]
        order = np.lexsort((regulators, -scores))[:top_k]
        rows.extend(regulators[order])
        cols.extend([target] * len(order))
    return sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=mask.shape
    )


def _raw_prior(context: BuildContext, evidence: PriorEvidence) -> sp.csr_matrix:
    if evidence.kind == "tf_peak":
        support = (context.peak_support_count > 0).astype(np.float32)
        raw = evidence.matrix.multiply(support[None, :]).dot(context.peak_gene_map)
    elif evidence.kind == "tf_gene":
        raw = evidence.matrix.copy()
    else:
        raise ValueError(f"unknown evidence kind: {evidence.kind}")
    raw = validate_nonnegative(raw, "A_kg_raw")
    return remove_self_loops(raw, evidence.tf_names, context.gene_names)


def _same_support(left: sp.csr_matrix, right: sp.csr_matrix) -> bool:
    a = left.copy().tocsr(); a.data[:] = 1
    b = right.copy().tocsr(); b.data[:] = 1
    return np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)


def validate_outputs(
    context: BuildContext,
    evidence: PriorEvidence,
    raw: sp.csr_matrix,
    normalized: sp.csr_matrix,
    mask: sp.csr_matrix,
    topk: sp.csr_matrix,
    top_k: int,
) -> dict[str, object]:
    expected = (len(evidence.tf_names), len(context.gene_names))
    checks = {
        "shape_exact": all(matrix.shape == expected for matrix in (raw, normalized, mask, topk)),
        "raw_nonnegative_finite": bool(raw.nnz == 0 or (np.isfinite(raw.data).all() and np.all(raw.data > 0))),
        "normalized_in_0_1": bool(normalized.nnz == 0 or (np.all(normalized.data > 0) and np.all(normalized.data <= 1))),
        "raw_normalized_mask_support_equal": _same_support(raw, normalized) and _same_support(raw, mask),
        "topk_is_subset": int(topk.multiply(mask).nnz) == int(topk.nnz),
        "topk_cap": bool(np.max(np.diff(topk.tocsc().indptr), initial=0) <= top_k),
        "no_self_loops": True,
        "registered_cells_positive": context.registered_cells > 0,
        "accessible_peaks_positive": int(np.count_nonzero(context.peak_support_count)) > 0,
    }
    target_index = {str(name): index for index, name in enumerate(context.gene_names)}
    for row, name in enumerate(evidence.tf_names):
        column = target_index.get(str(name))
        if column is not None and mask[row, column] != 0:
            checks["no_self_loops"] = False
            break
    status = "PASS" if all(checks.values()) and raw.nnz > 0 and topk.nnz > 0 else "FAIL"
    return {
        "status": status,
        "checks": checks,
        "counts": {
            "registered_cells": context.registered_cells,
            "peaks": len(context.peak_names),
            "accessible_peaks": int(np.count_nonzero(context.peak_support_count)),
            "genes": len(context.gene_names),
            "tfs": len(evidence.tf_names),
            "raw_edges": int(raw.nnz),
            "topk_edges": int(topk.nnz),
        },
    }


def _save_npz_atomic(path: Path, payload: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, path)


def _source_data(
    context: BuildContext,
    evidence: PriorEvidence,
    raw: sp.csr_matrix,
    topk: sp.csr_matrix,
    top_k: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = [{
        "record_type": "summary",
        "name": "all",
        "n_peaks": len(context.peak_names),
        "n_accessible_peaks": int(np.count_nonzero(context.peak_support_count)),
        "n_genes": len(context.gene_names),
        "n_tfs": len(evidence.tf_names),
        "raw_edges": int(raw.nnz),
        "topk_edges": int(topk.nnz),
        "top_k": top_k,
    }]
    raw_degree = np.diff(raw.indptr)
    top_degree = np.diff(topk.indptr)
    detected_lookup = {
        str(name): int(count) for name, count in zip(context.tf_names, context.tf_detected_cells)
    }
    for index, name in enumerate(evidence.tf_names):
        rows.append({
            "record_type": "tf", "name": str(name),
            "detected_cells": detected_lookup[str(name)],
            "raw_out_degree": int(raw_degree[index]),
            "topk_out_degree": int(top_degree[index]),
        })
    raw_in = np.diff(raw.tocsc().indptr)
    top_in = np.diff(topk.tocsc().indptr)
    for index, name in enumerate(context.gene_names):
        rows.append({
            "record_type": "gene", "name": str(name),
            "raw_in_degree": int(raw_in[index]),
            "topk_in_degree": int(top_in[index]),
        })
    return pd.DataFrame(rows)


def _input_records(config: SkeletonConfig) -> dict[str, object]:
    paths = {
        "config": config.path,
        "peaks_csv": config.peaks_csv,
        "gene_names": config.gene_names,
        "peak_gene_map": config.peak_gene_map,
        "h5ad": config.h5ad,
        "raw_h5": config.raw_h5,
        "metadata_csv": config.metadata_csv,
        "tf_catalog": config.tf_catalog,
        "palette": config.palette,
    }
    if config.tss_bed is not None:
        paths["tss_bed"] = config.tss_bed
    prior = config.raw["prior"]
    for key in ("motif_library", "motif_to_tf_map", "genome_fasta", "genome_fai", "matrix", "tf_names", "peak_names", "gene_names"):
        if prior.get(key):
            paths[f"prior_{key}"] = config.prior_path(key)
    return {name: file_record(path) for name, path in paths.items()}


def build_skeleton(config: SkeletonConfig | str | Path, *, resume: bool = False) -> Path:
    if not isinstance(config, SkeletonConfig):
        config = load_config(config)
    return _build_skeleton(config, resume=resume)


@guarded_stage("config.output_dir", "Candidate skeleton")
def _build_skeleton(config, *, resume=False):
    output = config.output_dir
    running_marker = output / "RUNNING.json"
    input_records = _input_records(config)
    if output.exists():
        if not resume:
            raise FileExistsError(f"refusing to overwrite existing output: {output}")
        validate_resume(config, input_records)
    else:
        output.mkdir(parents=True)
        atomic_json(running_marker, {
            "run_id": config.run_id,
            "status": "RUNNING",
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "resume_identity": _resume_identity(input_records),
        })
    mark_started(output)
    context = build_context(config)
    evidence = build_prior(config, context, output)
    raw = _raw_prior(context, evidence)
    normalized = within_tf_percentile(raw)
    mask = raw.copy(); mask.data[:] = 1.0
    top_k = int(config.raw["candidate"].get("top_k_per_target", 20))
    topk = top_k_per_target(mask, raw, top_k)
    validation = validate_outputs(context, evidence, raw, normalized, mask, topk, top_k)
    if validation["status"] != "PASS":
        atomic_json(output / "validation_report.json", validation)
        raise RuntimeError(f"skeleton validation failed: {validation['checks']}")

    sp.save_npz(output / "peak_gene_map.npz", context.peak_gene_map)
    sp.save_npz(output / "prior_evidence.npz", evidence.matrix)
    if evidence.score_matrix is not None:
        sp.save_npz(output / "prior_score.npz", evidence.score_matrix)
    sp.save_npz(output / "A_kg_raw.npz", raw)
    sp.save_npz(output / "A_kg.npz", normalized)
    sp.save_npz(output / "tf_gene_binary.npz", mask)
    sp.save_npz(output / "tf_gene_top20.npz", topk)
    save_axis(output / "tf_names.txt", evidence.tf_names)
    save_axis(output / "gene_names.txt", context.gene_names)
    save_axis(output / "peak_names.txt", context.peak_names)
    np.save(output / "peak_support_count.npy", context.peak_support_count)
    _save_npz_atomic(output / "skeleton_integrated.npz", {
        **csr_payload("A_kg", normalized),
        **csr_payload("A_kg_raw", raw),
        **csr_payload("tfgb", mask),
        **csr_payload("tfgb_top20", topk),
        "tf_names": evidence.tf_names.astype(str),
        "gene_names": context.gene_names.astype(str),
        "peak_names": context.peak_names.astype(str),
        "O_p": context.peak_support_count.astype(np.float32),
    })
    atomic_json(output / "context_audit.json", context.audits)
    atomic_json(output / "prior_audit.json", evidence.audit)
    atomic_json(output / "validation_report.json", validation)
    source = _source_data(context, evidence, raw, topk, top_k)
    parameters = {
        "provider": config.provider,
        "accessibility_mode": "support_only",
        "top_k_per_target": top_k,
        "allow_self_loops": False,
        "result_blind_fields_excluded": ["cell_type", "ZT", "predicted_phase", "Stage2_weights", "ground_truth"],
    }
    create_visual_bundle(
        output, source, palette_path=config.palette,
        input_records=input_records, parameters=parameters, decision="PASS",
    )
    manifest = {
        "schema_version": "1.0",
        "run_id": config.run_id,
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": sys.platform,
        "method": "CircaGRN candidate skeleton",
        "inputs": input_records,
        "parameters": parameters,
        "context_audit": context.audits,
        "prior_audit": evidence.audit,
        "validation": validation,
    }
    atomic_json(output / "build_manifest.json", manifest)
    atomic_json(output / "output_hashes.json", {
        path.name: file_record(path)
        for path in sorted(output.iterdir()) if path.is_file() and path.name != "RUNNING.json"
    })
    atomic_json(output / "COMPLETED.json", {
        "run_id": config.run_id,
        "status": "PASS",
        "completed_at": manifest["completed_at"],
        "skeleton_integrated_sha256": sha256_file(output / "skeleton_integrated.npz"),
    })
    running_marker.unlink()
    return output


def _resume_identity(input_records: dict[str, object]) -> dict[str, object]:
    return {
        "inputs": {name: {key: record[key] for key in ("path", "size_bytes", "sha256")}
                   for name, record in input_records.items()},
        "code": {path.name: sha256_file(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
    }


def validate_resume(config: SkeletonConfig, input_records: dict[str, object] | None = None) -> None:
    if (config.output_dir / "COMPLETED.json").exists():
        raise FileExistsError(f"completed output cannot be resumed: {config.output_dir}")
    marker = json.loads((config.output_dir / "RUNNING.json").read_text(encoding="utf-8"))
    if marker.get("run_id") != config.run_id or marker.get("status") != "RUNNING":
        raise ValueError("resume marker does not identify this running build")
    current = _resume_identity(_input_records(config) if input_records is None else input_records)
    if marker.get("resume_identity") != current:
        raise ValueError("resume inputs or code differ, or the old marker lacks verified identity; use a new output directory")
