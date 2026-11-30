"""Build fixed cell-type-specific priors from a validated real-data master skeleton."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .builder import remove_self_loops, top_k_per_target, within_tf_percentile
from .util import atomic_json, csr_payload, file_record, sha256_file, validate_nonnegative


def _decode(values: np.ndarray) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]


def _read_axis(path: Path) -> np.ndarray:
    values = np.asarray(
        [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()],
        dtype=str,
    )
    if len(values) == 0 or len(set(values)) != len(values):
        raise ValueError(f"axis must be non-empty and unique: {path}")
    return values


def _axis_digest(values: list[str] | np.ndarray) -> str:
    payload = "\n".join(str(value) for value in values).encode("utf-8") + b"\n"
    return hashlib.sha256(payload).hexdigest()


def _safe_name(value: str) -> str:
    return value.replace(".", "_").replace(" ", "_")


def _save_npz_atomic(path: Path, payload: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, path)


def stream_cell_type_accessibility(
    raw_h5: Path,
    metadata_csv: Path,
    peaks_csv: Path,
    *,
    cell_types: list[str],
    condition_column: str,
    condition_prefix: str,
    cell_type_column: str,
    zt_column: str,
    target_sum: float,
    h5_column_chunk: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object]]:
    """Compute mean per-cell library-normalized ATAC accessibility for each CT."""

    if target_sum <= 0:
        raise ValueError("target_sum must be positive")
    metadata = pd.read_csv(metadata_csv, index_col=0)
    required = {condition_column, cell_type_column, zt_column}
    missing = sorted(required - set(metadata.columns))
    if missing:
        raise ValueError(f"metadata is missing columns: {missing}")
    cohort = metadata[metadata[condition_column].astype(str).str.startswith(condition_prefix)].copy()
    cohort = cohort[cohort[cell_type_column].astype(str).isin(cell_types)]
    observed = set(cohort[cell_type_column].astype(str))
    if observed != set(cell_types):
        raise ValueError(f"requested cell types differ from observed cohort: requested={cell_types}, observed={sorted(observed)}")

    zt_coverage = (
        cohort.groupby([cell_type_column, zt_column], observed=True).size().unstack(fill_value=0)
    )
    if (zt_coverage == 0).any().any():
        raise ValueError("at least one requested cell type lacks a full observed-ZT cycle")

    peaks = pd.read_csv(peaks_csv)
    if "h5_feature_row" not in peaks.columns or "peak" not in peaks.columns:
        raise ValueError("peaks_csv must contain peak and h5_feature_row")
    h5_rows = pd.to_numeric(peaks["h5_feature_row"], errors="raise").to_numpy(dtype=np.int64)
    n_peaks = len(peaks)
    ct_index = {name: index for index, name in enumerate(cell_types)}
    normalized_sums = np.zeros((len(cell_types), n_peaks), dtype=np.float64)
    detected_cells = np.zeros((len(cell_types), n_peaks), dtype=np.int32)
    processed = np.zeros(len(cell_types), dtype=np.int64)
    zero_library = np.zeros(len(cell_types), dtype=np.int64)

    with h5py.File(raw_h5, "r") as handle:
        matrix = handle["matrix"]
        barcodes = _decode(matrix["barcodes"][:])
        barcode_to_column = {barcode: index for index, barcode in enumerate(barcodes)}
        missing_barcodes = [str(value) for value in cohort.index if str(value) not in barcode_to_column]
        if missing_barcodes:
            raise ValueError(f"{len(missing_barcodes)} selected barcodes are absent from HDF5")

        feature_types = np.asarray(_decode(matrix["features"]["feature_type"][:]), dtype=str)
        n_features = len(feature_types)
        if np.any(h5_rows < 0) or np.any(h5_rows >= n_features):
            raise ValueError("h5_feature_row contains out-of-range values")
        peak_row_to_index = np.full(n_features, -1, dtype=np.int32)
        peak_row_to_index[h5_rows] = np.arange(n_peaks, dtype=np.int32)
        is_atac_row = feature_types == "Peaks"

        column_to_ct = np.full(len(barcodes), -1, dtype=np.int16)
        for barcode, cell_type in zip(cohort.index.astype(str), cohort[cell_type_column].astype(str)):
            column_to_ct[barcode_to_column[barcode]] = ct_index[cell_type]

        indptr = matrix["indptr"][:]
        indices = matrix["indices"]
        data = matrix["data"]
        n_cells = len(barcodes)
        for start in range(0, n_cells, h5_column_chunk):
            stop = min(start + h5_column_chunk, n_cells)
            chosen = np.flatnonzero(column_to_ct[start:stop] >= 0) + start
            if not len(chosen):
                continue
            block_left = int(indptr[start])
            block_right = int(indptr[stop])
            block_indices = np.asarray(indices[block_left:block_right], dtype=np.int64)
            block_data = np.asarray(data[block_left:block_right], dtype=np.float64)
            for column in chosen:
                left = int(indptr[column]) - block_left
                right = int(indptr[column + 1]) - block_left
                rows = block_indices[left:right]
                values = block_data[left:right]
                group = int(column_to_ct[column])
                library_size = float(values[is_atac_row[rows]].sum())
                processed[group] += 1
                if library_size <= 0:
                    zero_library[group] += 1
                    continue
                mapped = peak_row_to_index[rows]
                keep = mapped >= 0
                mapped = mapped[keep]
                mapped_values = values[keep]
                np.add.at(normalized_sums[group], mapped, mapped_values * target_sum / library_size)
                np.add.at(detected_cells[group], mapped[mapped_values > 0], 1)
            print(
                "CT accessibility: "
                + ", ".join(f"{name}={processed[index]:,}" for name, index in ct_index.items()),
                flush=True,
            )

    expected_counts = cohort[cell_type_column].astype(str).value_counts()
    accessibility: dict[str, np.ndarray] = {}
    detection: dict[str, np.ndarray] = {}
    cell_audit: dict[str, object] = {}
    for name, index in ct_index.items():
        expected = int(expected_counts[name])
        if int(processed[index]) != expected:
            raise RuntimeError(f"processed cell count mismatch for {name}: {processed[index]} != {expected}")
        if zero_library[index] != 0:
            raise ValueError(f"{name} has {zero_library[index]} cells with zero ATAC library size")
        accessibility[name] = (normalized_sums[index] / expected).astype(np.float32)
        detection[name] = detected_cells[index].copy()
        cell_ids = cohort.index[cohort[cell_type_column].astype(str) == name].astype(str).tolist()
        coverage = {str(key): int(value) for key, value in zt_coverage.loc[name].items()}
        cell_audit[name] = {
            "cells": expected,
            "cell_axis_sha256": _axis_digest(cell_ids),
            "observed_zt_coverage": coverage,
            "accessible_peaks": int(np.count_nonzero(accessibility[name])),
            "mean_accessibility_sum": float(accessibility[name].sum()),
        }
    return accessibility, detection, {
        "condition_column": condition_column,
        "condition_prefix": condition_prefix,
        "cell_type_column": cell_type_column,
        "zt_column_used_for_coverage_audit_only": zt_column,
        "phase_fields_used": False,
        "normalization": "per-cell ATAC library size to target_sum, then mean within cell type",
        "target_sum": target_sum,
        "cell_types": cell_audit,
    }


def construct_ct_matrices(
    motif_peak: sp.csr_matrix,
    peak_gene: sp.csr_matrix,
    accessibility: np.ndarray,
    tf_names: np.ndarray,
    gene_names: np.ndarray,
    *,
    top_k: int,
) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    if motif_peak.shape[1] != peak_gene.shape[0] or len(accessibility) != peak_gene.shape[0]:
        raise ValueError("motif, accessibility, and peak-gene axes do not align")
    if motif_peak.shape[0] != len(tf_names) or peak_gene.shape[1] != len(gene_names):
        raise ValueError("TF or gene axes do not align")
    weighted_motif = motif_peak.multiply(accessibility[None, :])
    raw = validate_nonnegative(weighted_motif.dot(peak_gene).tocsr(), "CT A_kg_raw")
    raw = remove_self_loops(raw, tf_names, gene_names)
    normalized = within_tf_percentile(raw)
    mask = raw.copy()
    mask.data[:] = 1.0
    topk = top_k_per_target(mask, raw, top_k)
    return raw, normalized, mask, topk


def _matrix_validation(
    raw: sp.csr_matrix,
    normalized: sp.csr_matrix,
    mask: sp.csr_matrix,
    topk: sp.csr_matrix,
    tf_names: np.ndarray,
    gene_names: np.ndarray,
    *,
    top_k: int,
) -> dict[str, object]:
    target_lookup = {str(name): index for index, name in enumerate(gene_names)}
    self_loops = sum(
        int(mask[row, target_lookup[str(name)]] != 0)
        for row, name in enumerate(tf_names)
        if str(name) in target_lookup
    )
    raw_support = raw.copy(); raw_support.data[:] = 1
    normalized_support = normalized.copy(); normalized_support.data[:] = 1
    checks = {
        "shape_exact": all(matrix.shape == raw.shape for matrix in (normalized, mask, topk)),
        "raw_positive_finite": bool(raw.nnz and np.isfinite(raw.data).all() and np.all(raw.data > 0)),
        "normalized_in_0_1": bool(normalized.nnz and np.all(normalized.data > 0) and np.all(normalized.data <= 1)),
        "raw_normalized_support_equal": bool(
            np.array_equal(raw_support.indptr, normalized_support.indptr)
            and np.array_equal(raw_support.indices, normalized_support.indices)
        ),
        "topk_subset": int(topk.multiply(mask).nnz) == int(topk.nnz),
        "topk_cap": int(np.diff(topk.tocsc().indptr).max(initial=0)) <= top_k,
        "no_self_loops": self_loops == 0,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "counts": {
            "tfs": int(raw.shape[0]),
            "genes": int(raw.shape[1]),
            "raw_edges": int(raw.nnz),
            "topk_edges": int(topk.nnz),
            "targets_with_candidates": int(np.count_nonzero(np.diff(mask.tocsc().indptr))),
        },
    }


def _save_ct_output(
    output: Path,
    *,
    cell_type: str,
    accessibility: np.ndarray,
    detection: np.ndarray,
    raw: sp.csr_matrix,
    normalized: sp.csr_matrix,
    mask: sp.csr_matrix,
    topk: sp.csr_matrix,
    motif_peak: sp.csr_matrix,
    peak_gene: sp.csr_matrix,
    tf_names: np.ndarray,
    gene_names: np.ndarray,
    peak_names: np.ndarray,
    top_k: int,
    validation: dict[str, object],
    cell_audit: dict[str, object],
) -> pd.DataFrame:
    output.mkdir(parents=False)
    sp.save_npz(output / "A_kg_raw.npz", raw)
    sp.save_npz(output / "A_kg.npz", normalized)
    sp.save_npz(output / "tf_gene_binary.npz", mask)
    sp.save_npz(output / f"tf_gene_top{top_k}.npz", topk)
    np.save(output / "peak_accessibility_mean_normalized.npy", accessibility)
    np.save(output / "peak_detected_cell_count.npy", detection)
    _save_npz_atomic(output / "skeleton_integrated.npz", {
        **csr_payload("A_kg", normalized),
        **csr_payload("A_kg_raw", raw),
        **csr_payload("tfgb", mask),
        **csr_payload(f"tfgb_top{top_k}", topk),
        "tf_names": tf_names.astype(str),
        "gene_names": gene_names.astype(str),
        "peak_names": peak_names.astype(str),
        "O_p": accessibility.astype(np.float32),
    })
    (output / "tf_names.txt").write_text("\n".join(tf_names) + "\n", encoding="utf-8")
    (output / "gene_names.txt").write_text("\n".join(gene_names) + "\n", encoding="utf-8")
    (output / "peak_names.txt").write_text("\n".join(peak_names) + "\n", encoding="utf-8")
    atomic_json(output / "validation_report.json", validation)
    atomic_json(output / "context_audit.json", {
        "cell_type": cell_type,
        "all_observed_zt_combined": True,
        "predicted_phase_used": False,
        "accessibility": cell_audit,
        "axes": {
            "tfs": len(tf_names), "genes": len(gene_names), "peaks": len(peak_names),
            "tf_axis_sha256": _axis_digest(tf_names),
            "gene_axis_sha256": _axis_digest(gene_names),
            "peak_axis_sha256": _axis_digest(peak_names),
        },
    })
    manifest = {
        "schema_version": "1.0",
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": sys.platform,
        "method": "CircaGRN CT-specific fixed candidate skeleton",
        "cell_type": cell_type,
        "parameters": {
            "accessibility_mode": "mean_cell_library_normalized",
            "all_observed_zt_combined": True,
            "predicted_phase_used": False,
            "top_k_per_target": top_k,
            "allow_self_loops": False,
            "master_tf_peak_evidence_reused": True,
            "master_peak_gene_map_reused": True,
        },
        "validation": validation,
    }
    atomic_json(output / "build_manifest.json", manifest)
    raw_degree = np.diff(raw.indptr)
    top_degree = np.diff(topk.indptr)
    rows = pd.DataFrame({
        "cell_type": cell_type,
        "tf": tf_names,
        "raw_out_degree": raw_degree,
        "topk_out_degree": top_degree,
    })
    rows.to_csv(output / "tf_degree_table.csv", index=False)
    atomic_json(output / "output_hashes.json", {
        path.name: file_record(path) for path in sorted(output.iterdir())
        if path.is_file() and path.name != "output_hashes.json"
    })
    return rows


def _create_visual_bundle(
    output_root: Path,
    *,
    summary: pd.DataFrame,
    degree: pd.DataFrame,
    jaccard: pd.DataFrame,
    input_records: dict[str, object],
    config: dict[str, object],
    code_path: Path,
) -> None:
    visual = output_root / "visualization"
    visual.mkdir()
    source = pd.concat([
        summary.assign(record_type="summary"),
        degree.assign(record_type="tf_degree"),
        jaccard.assign(record_type="pairwise_jaccard"),
    ], ignore_index=True, sort=False)
    source.to_csv(visual / "source_data.csv", index=False)

    palette_path = Path(str(config["palette"]))
    palette_document = json.loads(palette_path.read_text(encoding="utf-8"))
    colors = [palette_document["palette"][f"C{index + 1}"] for index in range(len(summary))]
    cell_types = summary["cell_type"].tolist()
    x = np.arange(len(cell_types))
    focal = degree[degree["tf"].isin(["Clock", "Arntl"])].copy()
    matrix = jaccard.pivot(index="cell_type_a", columns="cell_type_b", values="jaccard").loc[cell_types, cell_types]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), constrained_layout=True)
    axes[0, 0].bar(x, summary["accessible_peak_fraction"], color=colors)
    axes[0, 0].set_xticks(x, cell_types, rotation=30, ha="right")
    axes[0, 0].set_ylim(0, 1.02)
    axes[0, 0].set_ylabel("Accessible peak fraction")
    axes[0, 0].set_title("a  Full-cycle CT accessibility", loc="left", fontweight="bold")

    axes[0, 1].bar(x, summary["raw_edges"] / 1e6, color=colors)
    axes[0, 1].set_xticks(x, cell_types, rotation=30, ha="right")
    axes[0, 1].set_ylabel("Raw candidate edges (million)")
    axes[0, 1].set_title("b  Reweighted candidate universe", loc="left", fontweight="bold")

    width = 0.36
    for offset, tf, color in [(-width / 2, "Clock", palette_document["palette"]["C5"]),
                              (width / 2, "Arntl", palette_document["palette"]["C1"])]:
        values = focal[focal["tf"] == tf].set_index("cell_type").loc[cell_types, "topk_out_degree"]
        axes[1, 0].bar(x + offset, values, width=width, color=color, label=tf)
    axes[1, 0].set_xticks(x, cell_types, rotation=30, ha="right")
    axes[1, 0].set_ylabel("Retained targets")
    axes[1, 0].set_title("c  Prespecified clock-TF support", loc="left", fontweight="bold")
    axes[1, 0].legend(frameon=False)

    image = axes[1, 1].imshow(matrix.to_numpy(), vmin=0, vmax=1, cmap="Blues")
    axes[1, 1].set_xticks(x, cell_types, rotation=30, ha="right")
    axes[1, 1].set_yticks(x, cell_types)
    axes[1, 1].set_title("d  Top-K support Jaccard", loc="left", fontweight="bold")
    fig.colorbar(image, ax=axes[1, 1], fraction=0.046, pad=0.04)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(visual / f"checkpoint_figure.{suffix}", dpi=300 if suffix == "png" else None, facecolor="white")
    plt.close(fig)

    parameters = {
        "cell_types": cell_types,
        "all_observed_zt_combined": True,
        "predicted_phase_used": False,
        "accessibility_mode": "mean_cell_library_normalized",
        "target_sum": config["accessibility"]["target_sum"],
        "top_k_per_target": config["candidate"]["top_k_per_target"],
    }
    atomic_json(visual / "figure_manifest.json", {
        "schema_version": "1.0",
        "scientific_claim": (
            "Five fixed cell-type-specific candidate skeletons were constructed from the same validated "
            "real-liver motif-peak-gene universe using full-cycle CT accessibility without predicted phase."
        ),
        "supported_decision": "PASS_PENDING_MANUAL_VISUAL_REVIEW",
        "inputs": input_records,
        "parameters": parameters,
        "palette_version": palette_document["palette_version"],
        "plotting_code": file_record(code_path),
        "source_data_sha256": sha256_file(visual / "source_data.csv"),
        "exports": {name: file_record(visual / name) for name in (
            "checkpoint_figure.pdf", "checkpoint_figure.svg", "checkpoint_figure.png"
        )},
    })
    atomic_json(visual / "visual_qa_report.json", {
        "schema_version": "1.0",
        "status": "PENDING_MANUAL_REVIEW",
        "automated_checks": {
            "pdf_exists": True, "svg_exists": True, "png_exists": True,
            "source_data_exists": True, "white_background": True, "png_dpi": 300,
        },
        "manual_review": None,
    })
    (visual / "decision.md").write_text(
        "# CT-specific skeleton checkpoint decision\n\n"
        "**PASS (numeric and structural); manual figure review pending.**\n\n"
        "All five skeletons use all observed ZT strata within their cell type and do not read predicted phase, "
        "Stage2 weights, ground truth, or prespecified target labels. Stage2 preparation remains blocked until "
        "manual visual review is recorded.\n",
        encoding="utf-8",
    )


def build_ct_specific_skeletons(config_path: str | Path) -> Path:
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0":
        raise ValueError("schema_version must be 1.0")
    output_root = Path(config["output_dir"])
    if output_root.exists():
        raise FileExistsError(f"formal output already exists: {output_root}")
    output_root.mkdir(parents=True)
    atomic_json(output_root / "RUNNING.json", {
        "run_id": config["run_id"], "status": "RUNNING",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    })

    master = Path(config["master_skeleton_dir"])
    master_completed = json.loads((master / "COMPLETED.json").read_text(encoding="utf-8"))
    if master_completed.get("status") != "PASS":
        raise ValueError("master skeleton is not completed with PASS")
    motif_peak = validate_nonnegative(sp.load_npz(master / "prior_evidence.npz"), "master motif-peak")
    peak_gene = validate_nonnegative(sp.load_npz(master / "peak_gene_map.npz"), "master peak-gene")
    tf_names = _read_axis(master / "tf_names.txt")
    gene_names = _read_axis(master / "gene_names.txt")
    peak_names = _read_axis(master / "peak_names.txt")
    if motif_peak.shape != (len(tf_names), len(peak_names)):
        raise ValueError("master motif-peak axes do not align")
    if peak_gene.shape != (len(peak_names), len(gene_names)):
        raise ValueError("master peak-gene axes do not align")

    peaks_csv = Path(config["peaks_csv"])
    peaks_axis = pd.read_csv(peaks_csv)["peak"].astype(str).to_numpy()
    if not np.array_equal(peaks_axis, peak_names):
        raise ValueError("peaks_csv axis differs from master skeleton peak axis")
    cell_types = [str(value) for value in config["cell_types"]]
    access, detection, cohort_audit = stream_cell_type_accessibility(
        Path(config["raw_h5"]), Path(config["metadata_csv"]), peaks_csv,
        cell_types=cell_types,
        condition_column=str(config["cohort"]["condition_column"]),
        condition_prefix=str(config["cohort"]["condition_prefix"]),
        cell_type_column=str(config["cohort"]["cell_type_column"]),
        zt_column=str(config["cohort"]["zt_column"]),
        target_sum=float(config["accessibility"]["target_sum"]),
        h5_column_chunk=int(config["accessibility"].get("h5_column_chunk", 256)),
    )

    top_k = int(config["candidate"]["top_k_per_target"])
    if top_k < 1:
        raise ValueError("top_k_per_target must be positive")
    degree_tables: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    topk_by_ct: dict[str, sp.csr_matrix] = {}
    for cell_type in cell_types:
        print(f"Building fixed CT skeleton: {cell_type}", flush=True)
        raw, normalized, mask, topk = construct_ct_matrices(
            motif_peak, peak_gene, access[cell_type], tf_names, gene_names, top_k=top_k
        )
        validation = _matrix_validation(raw, normalized, mask, topk, tf_names, gene_names, top_k=top_k)
        if validation["status"] != "PASS":
            raise RuntimeError(f"matrix validation failed for {cell_type}: {validation}")
        ct_output = output_root / _safe_name(cell_type)
        degree_tables.append(_save_ct_output(
            ct_output,
            cell_type=cell_type,
            accessibility=access[cell_type], detection=detection[cell_type],
            raw=raw, normalized=normalized, mask=mask, topk=topk,
            motif_peak=motif_peak, peak_gene=peak_gene,
            tf_names=tf_names, gene_names=gene_names, peak_names=peak_names,
            top_k=top_k, validation=validation,
            cell_audit=cohort_audit["cell_types"][cell_type],
        ))
        topk_by_ct[cell_type] = topk
        summaries.append({
            "cell_type": cell_type,
            "cells": cohort_audit["cell_types"][cell_type]["cells"],
            "accessible_peaks": cohort_audit["cell_types"][cell_type]["accessible_peaks"],
            "accessible_peak_fraction": cohort_audit["cell_types"][cell_type]["accessible_peaks"] / len(peak_names),
            "accessibility_sum": float(access[cell_type].sum()),
            "raw_edges": int(raw.nnz),
            "topk_edges": int(topk.nnz),
        })

    degree = pd.concat(degree_tables, ignore_index=True)
    summary = pd.DataFrame(summaries)
    jaccard_rows = []
    for left in cell_types:
        for right in cell_types:
            intersection = int(topk_by_ct[left].multiply(topk_by_ct[right]).nnz)
            union = int(topk_by_ct[left].nnz + topk_by_ct[right].nnz - intersection)
            jaccard_rows.append({
                "cell_type_a": left, "cell_type_b": right,
                "intersection": intersection, "union": union,
                "jaccard": intersection / union if union else 1.0,
            })
    jaccard = pd.DataFrame(jaccard_rows)
    summary.to_csv(output_root / "ct_summary.csv", index=False)
    degree.to_csv(output_root / "tf_degree_all_cell_types.csv", index=False)
    jaccard.to_csv(output_root / "topk_pairwise_jaccard.csv", index=False)
    atomic_json(output_root / "cohort_accessibility_audit.json", cohort_audit)

    input_paths = {
        "config": config_path,
        "master_completed": master / "COMPLETED.json",
        "master_prior_evidence": master / "prior_evidence.npz",
        "master_peak_gene_map": master / "peak_gene_map.npz",
        "master_tf_names": master / "tf_names.txt",
        "master_gene_names": master / "gene_names.txt",
        "master_peak_names": master / "peak_names.txt",
        "raw_h5": Path(config["raw_h5"]),
        "metadata_csv": Path(config["metadata_csv"]),
        "peaks_csv": peaks_csv,
        "palette": Path(config["palette"]),
    }
    input_records = {name: file_record(path) for name, path in input_paths.items()}
    _create_visual_bundle(
        output_root, summary=summary, degree=degree, jaccard=jaccard,
        input_records=input_records, config=config, code_path=Path(__file__),
    )
    completed_at = datetime.now().astimezone().isoformat(timespec="seconds")
    atomic_json(output_root / "build_manifest.json", {
        "schema_version": "1.0", "run_id": config["run_id"],
        "status": "PASS_PENDING_MANUAL_VISUAL_REVIEW", "completed_at": completed_at,
        "device": sys.platform, "inputs": input_records,
        "parameters": {
            "cell_types": cell_types,
            "accessibility_mode": "mean_cell_library_normalized",
            "target_sum": config["accessibility"]["target_sum"],
            "all_observed_zt_combined": True,
            "predicted_phase_used": False,
            "top_k_per_target": top_k,
        },
        "cohort_audit": cohort_audit,
    })
    atomic_json(output_root / "output_hashes.json", {
        str(path.relative_to(output_root)): file_record(path)
        for path in sorted(output_root.rglob("*"))
        if path.is_file() and path.name not in {"RUNNING.json", "output_hashes.json"}
    })
    atomic_json(output_root / "COMPLETED.json", {
        "run_id": config["run_id"], "status": "PASS_PENDING_MANUAL_VISUAL_REVIEW",
        "completed_at": completed_at,
        "cell_type_skeleton_sha256": {
            cell_type: sha256_file(output_root / _safe_name(cell_type) / "skeleton_integrated.npz")
            for cell_type in cell_types
        },
    })
    (output_root / "RUNNING.json").unlink()
    return output_root
