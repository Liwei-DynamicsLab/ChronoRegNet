"""Load real 10x liver inputs without converting the raw matrix to a dense object."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import SkeletonConfig
from .util import axis_digest, validate_nonnegative


@dataclass(frozen=True)
class BuildContext:
    peaks: pd.DataFrame
    peak_names: np.ndarray
    gene_names: np.ndarray
    tf_names: np.ndarray
    peak_gene_map: sp.csr_matrix
    peak_support_count: np.ndarray
    tf_detected_cells: np.ndarray
    registered_cells: int
    audits: dict[str, object]


def _decode(values: np.ndarray) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in values]


def load_axes(config: SkeletonConfig) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, sp.csr_matrix]:
    peaks = pd.read_csv(config.peaks_csv)
    required = {"peak", "chrom", "start", "end", "midpoint", "h5_feature_row"}
    missing = sorted(required - set(peaks.columns))
    if missing:
        raise ValueError(f"peaks_csv is missing columns: {missing}")
    peaks = peaks.copy()
    for column in ("start", "end", "midpoint", "h5_feature_row"):
        peaks[column] = pd.to_numeric(peaks[column], errors="raise").astype(np.int64)
    if peaks["peak"].duplicated().any():
        raise ValueError("peak axis contains duplicate names")
    if (peaks["start"] < 0).any() or (peaks["end"] <= peaks["start"]).any():
        raise ValueError("peak coordinates must be BED0 half-open intervals")
    expected_midpoint = ((peaks["start"] + peaks["end"]) // 2).to_numpy()
    if not np.array_equal(expected_midpoint, peaks["midpoint"].to_numpy()):
        raise ValueError("peak midpoint column is inconsistent with BED0 coordinates")
    genes = np.asarray([
        line.strip() for line in config.gene_names.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ], dtype=str)
    if len(genes) == 0 or len(set(genes)) != len(genes):
        raise ValueError("gene axis must be non-empty and unique")
    peak_gene_map = validate_nonnegative(sp.load_npz(config.peak_gene_map), "peak_gene_map")
    expected = (len(peaks), len(genes))
    if peak_gene_map.shape != expected:
        raise ValueError(f"peak_gene_map shape {peak_gene_map.shape} != {expected}")
    if np.any(np.diff(peak_gene_map.tocsc().indptr) == 0):
        raise ValueError("peak_gene_map has at least one empty target-gene column")
    return peaks, peaks["peak"].astype(str).to_numpy(), genes, peak_gene_map


def load_tf_axis(config: SkeletonConfig, genes: np.ndarray) -> np.ndarray:
    catalog = [line.strip() for line in config.tf_catalog.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    catalog_lookup = {name.casefold(): name for name in catalog}
    selected = [gene for gene in genes if gene.casefold() in catalog_lookup]
    if not selected:
        raise ValueError("no target-axis genes overlap the TF catalog")
    return np.asarray(selected, dtype=str)


def _registered_columns(config: SkeletonConfig, barcodes: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    metadata = pd.read_csv(config.metadata_csv, index_col=0)
    cohort = config.raw["cohort"]
    condition_column = str(cohort.get("condition_column", "group"))
    condition_value = str(cohort.get("condition_value", "WT"))
    if condition_column not in metadata.columns:
        raise ValueError(f"metadata lacks condition column {condition_column!r}")
    condition_match = str(cohort.get("condition_match", "exact"))
    labels = metadata[condition_column].astype(str)
    if condition_match == "exact":
        keep = labels == condition_value
    elif condition_match == "prefix":
        keep = labels.str.startswith(condition_value)
    else:
        raise ValueError("cohort.condition_match must be 'exact' or 'prefix'")
    registered = metadata[keep].copy()
    barcode_to_col = {barcode: index for index, barcode in enumerate(barcodes)}
    missing = [str(value) for value in registered.index if str(value) not in barcode_to_col]
    if missing:
        raise ValueError(
            f"{len(missing)} registered metadata barcodes are absent from the HDF5; "
            f"examples={missing[:5]}"
        )
    columns = np.asarray([barcode_to_col[str(value)] for value in registered.index], dtype=np.int64)
    expected = cohort.get("expected_registered_cells")
    if expected is not None and len(columns) != int(expected):
        raise ValueError(f"registered cell count {len(columns)} != expected {expected}")
    return columns, registered


def compute_accessibility_and_tf_detection(
    config: SkeletonConfig,
    peaks: pd.DataFrame,
    tf_names: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, dict[str, object]]:
    """Stream one 10x CSC HDF5 to compute pooled-WT support and TF detection."""

    with h5py.File(config.raw_h5, "r") as handle:
        matrix = handle["matrix"]
        barcodes = _decode(matrix["barcodes"][:])
        selected_columns, registered = _registered_columns(config, barcodes)
        features = matrix["features"]
        feature_names = _decode(features["name"][:])
        feature_types = _decode(features["feature_type"][:])
        n_features = len(feature_names)
        n_cells = len(barcodes)
        peak_row_to_index = np.full(n_features, -1, dtype=np.int32)
        h5_peak_rows = peaks["h5_feature_row"].to_numpy(dtype=np.int64)
        if np.any(h5_peak_rows < 0) or np.any(h5_peak_rows >= n_features):
            raise ValueError("h5_feature_row contains out-of-range indices")
        peak_row_to_index[h5_peak_rows] = np.arange(len(peaks), dtype=np.int32)

        tf_lookup = {name.casefold(): index for index, name in enumerate(tf_names)}
        tf_row_to_index = np.full(n_features, -1, dtype=np.int32)
        for row, (name, feature_type) in enumerate(zip(feature_names, feature_types)):
            if feature_type == "Gene Expression":
                tf_index = tf_lookup.get(name.casefold())
                if tf_index is not None:
                    tf_row_to_index[row] = tf_index

        peak_counts = np.zeros(len(peaks), dtype=np.int32)
        tf_counts = np.zeros(len(tf_names), dtype=np.int32)
        selected_mask = np.zeros(n_cells, dtype=bool)
        selected_mask[selected_columns] = True
        indptr = matrix["indptr"][:]
        indices = matrix["indices"]
        chunk_cells = int(config.raw["cohort"].get("h5_column_chunk", 256))
        processed = 0
        for start in range(0, n_cells, chunk_cells):
            stop = min(start + chunk_cells, n_cells)
            chosen = np.flatnonzero(selected_mask[start:stop]) + start
            if len(chosen) == 0:
                continue
            block_left = int(indptr[start])
            block_right = int(indptr[stop])
            block_indices = np.asarray(indices[block_left:block_right], dtype=np.int64)
            for column in chosen:
                left = int(indptr[column]) - block_left
                right = int(indptr[column + 1]) - block_left
                rows = block_indices[left:right]
                peak_indices = peak_row_to_index[rows]
                peak_indices = peak_indices[peak_indices >= 0]
                if len(peak_indices):
                    peak_counts[np.unique(peak_indices)] += 1
                tf_indices = tf_row_to_index[rows]
                tf_indices = tf_indices[tf_indices >= 0]
                if len(tf_indices):
                    tf_counts[np.unique(tf_indices)] += 1
                processed += 1
            print(f"cohort support: {processed:,}/{len(selected_columns):,} cells", flush=True)

    if processed != len(selected_columns):
        raise RuntimeError("streamed cell count is inconsistent with the registered cohort")
    audit = {
        "registered_cells": int(processed),
        "metadata_columns": list(registered.columns),
        "accessible_peaks": int(np.count_nonzero(peak_counts)),
        "peaks": int(len(peaks)),
        "tf_catalog_overlap": int(len(tf_names)),
        "h5_feature_rows": int(n_features),
        "h5_cells": int(n_cells),
    }
    return peak_counts, tf_counts, processed, audit


def rebuild_peak_gene_map(
    peaks: pd.DataFrame,
    genes: np.ndarray,
    tss_bed: Path,
    *,
    window_bp: int,
    decay_bp: float,
) -> tuple[sp.csr_matrix, pd.DataFrame]:
    """Rebuild peak-by-gene distance weights, taking the max over alternative TSSs."""

    tss = pd.read_csv(
        tss_bed, sep="\t", header=None,
        names=["chrom", "start", "end", "gene", "score", "strand"],
    )
    tss["tss"] = ((tss["start"].astype(np.int64) + tss["end"].astype(np.int64)) // 2)
    tss = tss[tss["gene"].astype(str).isin(set(genes))]
    peak_by_chrom = {
        chrom: (group.index.to_numpy(dtype=np.int32), group["midpoint"].to_numpy(dtype=np.int64))
        for chrom, group in peaks.groupby("chrom", sort=False)
    }
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    audits: list[dict[str, object]] = []
    by_gene = {str(gene): group for gene, group in tss.groupby("gene", sort=False)}
    for gene_index, gene in enumerate(genes):
        per_peak: dict[int, float] = {}
        gene_tss = by_gene.get(str(gene))
        if gene_tss is None:
            audits.append({"gene": gene, "n_tss_records": 0, "n_mapped_peaks": 0, "weight_sum": 0.0})
            continue
        for chrom, chrom_tss in gene_tss.groupby("chrom", sort=False):
            if chrom not in peak_by_chrom:
                continue
            peak_indices, peak_midpoints = peak_by_chrom[chrom]
            for tss_position in chrom_tss["tss"].to_numpy(dtype=np.int64):
                distances = np.abs(peak_midpoints - tss_position)
                for peak_index, distance in zip(peak_indices[distances <= window_bp], distances[distances <= window_bp]):
                    weight = math.exp(-float(distance) / decay_bp)
                    if weight > per_peak.get(int(peak_index), -1.0):
                        per_peak[int(peak_index)] = weight
        ordered = sorted(per_peak.items())
        rows.extend(index for index, _ in ordered)
        cols.extend([gene_index] * len(ordered))
        values.extend(weight for _, weight in ordered)
        audits.append({
            "gene": gene,
            "n_tss_records": int(len(gene_tss)),
            "n_mapped_peaks": int(len(ordered)),
            "weight_sum": float(sum(weight for _, weight in ordered)),
        })
    matrix = sp.coo_matrix(
        (np.asarray(values, dtype=np.float32), (rows, cols)),
        shape=(len(peaks), len(genes)),
    ).tocsr()
    matrix.sort_indices()
    return matrix, pd.DataFrame(audits)


def _compare_sparse(left: sp.csr_matrix, right: sp.csr_matrix) -> dict[str, object]:
    if left.shape != right.shape:
        return {"status": "FAIL", "reason": "shape_mismatch"}
    delta = (left - right).tocsr()
    delta.eliminate_zeros()
    max_abs = float(np.max(np.abs(delta.data))) if delta.nnz else 0.0
    return {
        "status": "PASS" if max_abs <= 1e-7 else "FAIL",
        "left_nnz": int(left.nnz),
        "right_nnz": int(right.nnz),
        "delta_nnz": int(delta.nnz),
        "max_abs_delta": max_abs,
    }


def build_context(config: SkeletonConfig) -> BuildContext:
    peaks, peak_names, genes, reference_map = load_axes(config)
    tf_catalog_overlap = load_tf_axis(config, genes)
    peak_counts, tf_counts, registered_cells, cohort_audit = compute_accessibility_and_tf_detection(
        config, peaks, tf_catalog_overlap
    )
    minimum = int(config.raw["tf_catalog"].get("min_detected_cells", 10))
    retained = tf_counts >= minimum
    tf_names = tf_catalog_overlap[retained]
    tf_detected = tf_counts[retained]
    if len(tf_names) == 0:
        raise ValueError("no TF remains after the detected-cell gate")

    map_audit: dict[str, object] = {"mode": "registered_reference"}
    peak_gene_map = reference_map
    if config.tss_bed is not None:
        candidate = config.raw["candidate"]
        rebuilt, gene_audit = rebuild_peak_gene_map(
            peaks,
            genes,
            config.tss_bed,
            window_bp=int(candidate.get("tss_window_bp", 500_000)),
            decay_bp=float(candidate.get("tss_decay_bp", 100_000.0)),
        )
        comparison = _compare_sparse(rebuilt, reference_map)
        if comparison["status"] != "PASS":
            raise ValueError(f"rebuilt peak-gene map disagrees with the registered reference: {comparison}")
        peak_gene_map = rebuilt
        map_audit = {
            "mode": "deterministically_rebuilt_and_matched_reference",
            "comparison": comparison,
            "genes_with_tss": int((gene_audit["n_tss_records"] > 0).sum()),
        }

    adata = ad.read_h5ad(config.h5ad, backed="r")
    try:
        h5ad_genes = np.asarray(adata.var_names.astype(str), dtype=str)
        h5ad_cells = int(adata.n_obs)
    finally:
        adata.file.close()
    if not np.array_equal(h5ad_genes, genes):
        raise ValueError("H5AD var axis does not exactly match gene_names")
    if h5ad_cells != registered_cells:
        raise ValueError("H5AD cell count does not match the registered raw-HDF5 cohort")

    audits = {
        "axes": {
            "peaks": int(len(peaks)),
            "genes": int(len(genes)),
            "peak_axis_sha256": axis_digest(peak_names),
            "gene_axis_sha256": axis_digest(genes),
        },
        "cohort": cohort_audit,
        "tf_gate": {
            "minimum_detected_cells": minimum,
            "catalog_overlap": int(len(tf_catalog_overlap)),
            "retained": int(len(tf_names)),
            "removed": int((~retained).sum()),
        },
        "peak_gene_map": map_audit,
    }
    return BuildContext(
        peaks=peaks,
        peak_names=peak_names,
        gene_names=genes,
        tf_names=tf_names,
        peak_gene_map=peak_gene_map,
        peak_support_count=peak_counts,
        tf_detected_cells=tf_detected,
        registered_cells=registered_cells,
        audits=audits,
    )
