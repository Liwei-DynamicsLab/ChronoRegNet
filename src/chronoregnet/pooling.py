"""Pool raw RNA within cell type and condition using circular nearest neighbors."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
from scipy.special import i0e, i1e
from sklearn.neighbors import NearestNeighbors

from chronoregnet._execution.execution import file_record


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)


def read_lines(path: Path) -> list[str]:
    values = path.read_text(encoding="utf-8-sig").splitlines()
    if not values or any(not value.strip() for value in values) or len(set(values)) != len(values):
        raise ValueError(f"Identifiers must be nonempty and unique: {path}")
    if any(value != value.strip() for value in values):
        raise ValueError(f"Identifiers must not contain surrounding whitespace: {path}")
    return values


def load_stage1_latent(stage1_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    phase_path = stage1_dir / "stage1_phases.npy"
    kappa_path = stage1_dir / "stage1_kappa.npy"
    if not phase_path.is_file() or not kappa_path.is_file():
        raise FileNotFoundError(
            "Stage1 output must contain stage1_phases.npy and stage1_kappa.npy"
        )
    phase = np.asarray(np.load(phase_path), dtype=np.float32).squeeze()
    kappa = np.asarray(np.load(kappa_path), dtype=np.float32).squeeze()
    if phase.ndim != 1 or kappa.ndim != 1 or phase.shape != kappa.shape:
        raise ValueError(
            f"Invalid Stage1 latent shapes: phase={phase.shape}, kappa={kappa.shape}"
        )
    if not np.isfinite(phase).all() or not np.isfinite(kappa).all():
        raise ValueError("Stage1 phase or kappa contains non-finite values")
    if np.any(kappa < 0):
        raise ValueError("Stage1 kappa must be nonnegative")
    return np.mod(phase, 2.0 * np.pi), kappa


def _validate_raw_counts(matrix: sp.csr_matrix) -> sp.csr_matrix:
    matrix = sp.csr_matrix(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("RNA counts must be a cells x genes matrix")
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("RNA counts contain negative or non-finite values")
    if not np.equal(matrix.data, np.rint(matrix.data)).all():
        raise ValueError("RNA input must contain raw integer counts")
    return matrix


def load_rna(
    matrix_path: Path,
    barcode_path: Path,
    gene_path: Path,
    metadata_path: Path,
    *,
    orientation: str | None = None,
    umi_key: str | None = None,
) -> tuple[sp.csr_matrix, pd.DataFrame, list[str]]:
    barcodes = read_lines(barcode_path)
    genes = read_lines(gene_path)
    if orientation not in (None, "cells_by_genes", "genes_by_cells"):
        raise ValueError("Invalid Matrix Market orientation")
    if len(genes) == len(barcodes) and (orientation is None or not umi_key):
        raise ValueError(
            "Square Matrix Market input requires --rna_orientation and an independent "
            "--rna_umi_key in --cell_meta or a labeled H5AD input"
        )
    matrix = sp.csr_matrix(sio.mmread(matrix_path), dtype=np.float64)
    if orientation == "genes_by_cells" or (
            orientation is None and matrix.shape == (len(genes), len(barcodes))):
        matrix = matrix.T.tocsr()
    if matrix.shape != (len(barcodes), len(genes)):
        raise ValueError(
            f"RNA shape {matrix.shape} does not match "
            f"{len(barcodes)} barcodes x {len(genes)} genes"
        )

    id_columns = ("barcode", "cell_id", "cell", "Cell")
    metadata = pd.read_csv(metadata_path, encoding="utf-8-sig", dtype=dict.fromkeys(id_columns, str))
    if len(metadata) != len(barcodes):
        raise ValueError(
            f"Metadata rows {len(metadata)} != barcode count {len(barcodes)}"
        )
    barcode_columns = [key for key in id_columns if key in metadata]
    if not barcode_columns:
        raise ValueError("Metadata requires an explicit cell ID column")
    for key in barcode_columns:
        if metadata[key].isna().any() or metadata[key].tolist() != barcodes:
            raise ValueError(f"Metadata column {key!r} is not aligned with RNA barcodes")
    matrix = _validate_raw_counts(matrix)
    if umi_key is not None:
        if umi_key not in metadata or umi_key in barcode_columns:
            raise ValueError(f"Missing independent RNA UMI column {umi_key!r}")
        expected = pd.to_numeric(metadata[umi_key], errors="raise").to_numpy()
        if not np.array_equal(matrix.sum(axis=1).A1, expected):
            raise ValueError("RNA row sums disagree with independent per-cell UMI totals")
    metadata = metadata.copy()
    metadata.index = pd.Index(barcodes, name="barcode")
    return matrix, metadata, genes


def load_rna_h5ad(
    h5ad_path: Path,
    metadata_path: Path | None = None,
) -> tuple[sp.csr_matrix, pd.DataFrame, list[str]]:
    """Read only ``X``, ``obs`` and the gene axis from a registered H5AD.

    The file is opened in backed mode so large ``obsm`` arrays are not loaded.
    An optional external metadata table must contain an explicit barcode/cell ID
    column and is aligned by name rather than by row position.
    """

    try:
        import anndata as ad
    except ImportError as exc:
        raise RuntimeError(
            "The H5AD input route requires anndata in the active Python environment"
        ) from exc

    adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        barcodes = adata.obs_names.astype(str).tolist()
        genes = adata.var_names.astype(str).tolist()
        matrix = adata.X[:]
        metadata = adata.obs.copy()
    finally:
        adata.file.close()

    if len(set(barcodes)) != len(barcodes):
        raise ValueError("H5AD observation names are not unique")
    if len(set(genes)) != len(genes):
        raise ValueError("H5AD variable names are not unique")
    matrix = _validate_raw_counts(sp.csr_matrix(matrix))
    metadata.index = pd.Index(barcodes, name="cell_id")

    if metadata_path is not None:
        external = pd.read_csv(metadata_path, encoding="utf-8-sig")
        barcode_columns = [
            column
            for column in ("barcode", "cell_id", "cell", "Cell")
            if column in external.columns
        ]
        if not barcode_columns:
            raise ValueError(
                "External H5AD metadata requires barcode/cell_id/cell/Cell"
            )
        key = barcode_columns[0]
        external_ids = external[key].astype(str)
        if external_ids.duplicated().any():
            raise ValueError(f"External metadata column {key!r} is not unique")
        external = external.set_index(external_ids, drop=False)
        missing = pd.Index(barcodes).difference(external.index)
        extra = external.index.difference(pd.Index(barcodes))
        if len(missing) or len(extra):
            raise ValueError(
                "External metadata and H5AD cells differ: "
                f"missing={len(missing)}, extra={len(extra)}"
            )
        metadata = external.loc[barcodes].copy()
        metadata.index = pd.Index(barcodes, name="cell_id")
    return matrix, metadata, genes


def build_within_group_circular_knn(
    phase: np.ndarray,
    groups: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    phase = np.asarray(phase)
    groups = np.asarray(groups)
    if (phase.ndim != 1 or not len(phase) or groups.shape != phase.shape or
            not np.isfinite(phase).all() or pd.isna(groups).any()):
        raise ValueError("Phase and group vectors must be finite, nonempty and cell aligned")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be at least 1")
    n_cells = len(phase)
    neighbor_idx = np.full((n_cells, k), -1, dtype=np.int64)
    neighbor_distance = np.full((n_cells, k), np.nan, dtype=np.float32)
    coordinates = np.column_stack((np.cos(phase), np.sin(phase)))

    for group in pd.unique(groups):
        group_idx = np.flatnonzero(groups == group)
        if len(group_idx) <= k:
            raise ValueError(
                f"Cell type {group!r} has {len(group_idx)} cells; K={k} requires K+1"
            )
        model = NearestNeighbors(
            n_neighbors=k + 1,
            algorithm="ball_tree",
            metric="euclidean",
        )
        model.fit(coordinates[group_idx])
        chord, local_idx = model.kneighbors(coordinates[group_idx])
        is_nonself = local_idx != np.arange(len(group_idx))[:, None]
        nonself_rank = np.cumsum(is_nonself, axis=1)
        keep = is_nonself & (nonself_rank <= k)
        if not np.all(keep.sum(axis=1) == k):
            raise RuntimeError(
                f"Cell type {group!r} did not return K={k} non-self neighbours"
            )
        selected_local = local_idx[keep].reshape(len(group_idx), k)
        selected_chord = chord[keep].reshape(len(group_idx), k)
        neighbor_idx[group_idx] = group_idx[selected_local]
        neighbor_distance[group_idx] = (
            2.0 * np.arcsin(np.clip(selected_chord / 2.0, 0.0, 1.0))
        ).astype(np.float32)

    if (neighbor_idx < 0).any():
        raise RuntimeError("KNN construction left invalid neighbour entries")
    if np.any(neighbor_idx == np.arange(n_cells)[:, None]):
        raise RuntimeError("KNN construction retained source cells as neighbours")
    sorted_neighbors = np.sort(neighbor_idx, axis=1)
    if np.any(sorted_neighbors[:, 1:] == sorted_neighbors[:, :-1]):
        raise RuntimeError("KNN construction returned duplicate neighbours")
    if np.any(groups[neighbor_idx] != groups[:, None]):
        raise RuntimeError("Cross-cell-type neighbours detected")
    return neighbor_idx, neighbor_distance


def build_pooler(neighbor_idx: np.ndarray) -> sp.csr_matrix:
    neighbor_idx = np.asarray(neighbor_idx)
    if (neighbor_idx.ndim != 2 or min(neighbor_idx.shape) < 1 or
            not np.issubdtype(neighbor_idx.dtype, np.integer) or
            np.any(neighbor_idx < 0) or np.any(neighbor_idx >= len(neighbor_idx))):
        raise ValueError("Neighbor indices must be a nonempty, in-range integer matrix")
    n_cells, k = neighbor_idx.shape
    rows = np.concatenate(
        (
            np.arange(n_cells, dtype=np.int32),
            np.repeat(np.arange(n_cells, dtype=np.int32), k),
        )
    )
    columns = np.concatenate(
        (
            np.arange(n_cells, dtype=np.int32),
            neighbor_idx.reshape(-1).astype(np.int32, copy=False),
        )
    )
    pooler = sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, columns)),
        shape=(n_cells, n_cells),
        dtype=np.float32,
    )
    pooler.sum_duplicates()
    pooler.data[:] = 1.0
    if not np.all(np.asarray(pooler.sum(axis=1)).ravel() == k + 1):
        raise RuntimeError("Pooling rows do not contain exactly self + K neighbours")
    return pooler


def circular_pool_phase(
    phase: np.ndarray,
    neighbor_idx: np.ndarray,
) -> np.ndarray:
    pooled_sin = np.sin(phase) + np.sin(phase[neighbor_idx]).sum(axis=1)
    pooled_cos = np.cos(phase) + np.cos(phase[neighbor_idx]).sum(axis=1)
    return np.mod(np.arctan2(pooled_sin, pooled_cos), 2.0 * np.pi).astype(
        np.float32
    )


def _inverse_von_mises_resultant(resultant: np.ndarray) -> np.ndarray:
    r = np.clip(np.asarray(resultant, dtype=np.float64), 0.0, 1.0 - 1e-7)
    kappa = np.empty_like(r)
    low = r < 0.53
    middle = (r >= 0.53) & (r < 0.85)
    kappa[low] = 2.0 * r[low] + r[low] ** 3 + 5.0 * r[low] ** 5 / 6.0
    kappa[middle] = -0.4 + 1.39 * r[middle] + 0.43 / (1.0 - r[middle])
    high = ~(low | middle)
    kappa[high] = 1.0 / (
        r[high] ** 3 - 4.0 * r[high] ** 2 + 3.0 * r[high]
    )
    return np.maximum(kappa, 0.0).astype(np.float32)


def uncertainty_weighted_pool_phase(
    phase: np.ndarray,
    kappa: np.ndarray,
    neighbor_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool von Mises phase posteriors by their first circular moments."""
    phase = np.asarray(phase, dtype=np.float64).reshape(-1)
    kappa = np.asarray(kappa, dtype=np.float64).reshape(-1)
    if len(phase) != len(kappa) or neighbor_idx.shape[0] != len(phase):
        raise ValueError("phase, kappa, and neighbor axes do not match")
    if not np.isfinite(phase).all() or not np.isfinite(kappa).all() or np.any(kappa < 0):
        raise ValueError("phase/kappa must be finite and kappa must be non-negative")
    rho = i1e(kappa) / np.maximum(i0e(kappa), np.finfo(np.float64).tiny)
    moment = rho * np.exp(1j * phase)
    members = np.column_stack((np.arange(len(phase)), neighbor_idx))
    pooled = moment[members].mean(axis=1)
    pooled_phase = np.mod(np.angle(pooled), 2.0 * np.pi).astype(np.float32)
    pooled_phase[pooled_phase >= np.float32(2.0 * np.pi)] = 0.0
    pooled_kappa = _inverse_von_mises_resultant(np.abs(pooled))
    return pooled_phase, pooled_kappa


def write_dense_npy(
    path: Path,
    matrix: sp.csr_matrix,
    row_chunk_size: int,
) -> None:
    if row_chunk_size < 1:
        raise ValueError("dense_row_chunk_size must be at least 1")
    output = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=matrix.shape,
    )
    for start in range(0, matrix.shape[0], row_chunk_size):
        stop = min(start + row_chunk_size, matrix.shape[0])
        output[start:stop] = matrix[start:stop].toarray().astype(
            np.float32,
            copy=False,
        )
        if stop == matrix.shape[0] or stop % 1000 == 0:
            LOGGER.info("Dense RNA export: %d/%d rows", stop, matrix.shape[0])
    output.flush()
    del output


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Within-cell-type unweighted RNA KNN sum pooling"
    )
    parser.add_argument("--stage1_dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rna_mtx", type=Path)
    source.add_argument("--rna_h5ad", type=Path)
    parser.add_argument("--rna_barcodes", type=Path)
    parser.add_argument("--rna_genes", type=Path)
    parser.add_argument("--rna_orientation", choices=("cells_by_genes", "genes_by_cells"),
                        help="Source axis order of the Matrix Market file (required if square)")
    parser.add_argument("--rna_umi_key", help="Independent cell metadata column of RNA totals "
                        "over the same genes (required for square Matrix Market files)")
    parser.add_argument("--cell_meta", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--celltype_key", default="cell_type")
    parser.add_argument("--condition_key", default="condition")
    parser.add_argument("--dense_row_chunk_size", type=int, default=256)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    if args.dense_row_chunk_size < 1:
        raise ValueError("dense_row_chunk_size must be positive")
    if args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing KNN output: {args.output_dir}"
        )
    rna_h5ad = getattr(args, "rna_h5ad", None)
    rna_mtx = getattr(args, "rna_mtx", None)
    orientation = getattr(args, "rna_orientation", None)
    umi_key = getattr(args, "rna_umi_key", None)
    cell_meta = getattr(args, "cell_meta", None)
    input_paths = [
        args.stage1_dir / "stage1_phases.npy",
        args.stage1_dir / "stage1_kappa.npy",
    ]
    if rna_h5ad is not None:
        if orientation is not None or umi_key is not None:
            raise ValueError("--rna_orientation and --rna_umi_key apply to Matrix Market files only")
        input_paths.append(rna_h5ad)
        if cell_meta is not None:
            input_paths.append(cell_meta)
        source_mode = "registered_h5ad"
    else:
        matrix_market_paths = [
            rna_mtx,
            getattr(args, "rna_barcodes", None),
            getattr(args, "rna_genes", None),
            cell_meta,
        ]
        if any(path is None for path in matrix_market_paths):
            raise ValueError(
                "Matrix Market mode requires --rna_mtx, --rna_barcodes, "
                "--rna_genes, and --cell_meta"
            )
        input_paths.extend(matrix_market_paths)
        source_mode = "matrix_market"
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))

    phase_source, kappa = load_stage1_latent(args.stage1_dir)
    if rna_h5ad is not None:
        rna, metadata, genes = load_rna_h5ad(rna_h5ad, cell_meta)
    else:
        rna, metadata, genes = load_rna(
            rna_mtx,
            args.rna_barcodes,
            args.rna_genes,
            cell_meta,
            orientation=orientation,
            umi_key=umi_key,
        )
    if rna.shape[0] != len(phase_source):
        raise ValueError(
            f"RNA cells {rna.shape[0]} != Stage1 cells {len(phase_source)}"
        )
    id_path = args.stage1_dir / "cell_ids.npy"
    if id_path.is_file():
        stage1_ids = np.load(id_path, allow_pickle=False)
        if stage1_ids.ndim != 1:
            raise ValueError("Stage1 cell_ids.npy must be one dimensional")
        stage1_ids = stage1_ids.astype(str).tolist()
    else:
        id_path = args.stage1_dir / "stage1_phases_full.csv"
        if not id_path.is_file():
            raise FileNotFoundError("Stage1 export requires an explicit cell identity axis")
        table = pd.read_csv(id_path, dtype={"cell_id": str})
        if "cell_id" not in table or table["cell_id"].isna().any():
            raise ValueError("Stage1 phase table lacks valid cell_id values")
        stage1_ids = table["cell_id"].tolist()
    if (len(set(stage1_ids)) != len(stage1_ids) or any(not v.strip() for v in stage1_ids) or
            stage1_ids != metadata.index.astype(str).tolist()):
        raise ValueError("Stage1 and RNA cell IDs differ in identity or order")
    input_paths.append(id_path)
    if args.celltype_key not in metadata.columns:
        raise ValueError(f"Metadata lacks required column {args.celltype_key!r}")
    if metadata[args.celltype_key].isna().any():
        raise ValueError(f"Metadata column {args.celltype_key!r} contains NA")

    condition_key = getattr(args, "condition_key", "condition")
    if condition_key not in metadata.columns:
        raise ValueError(f"Metadata lacks required column {condition_key!r}")
    if metadata[condition_key].isna().any():
        raise ValueError(f"Metadata column {condition_key!r} contains NA")
    for key in (args.celltype_key, condition_key):
        values = metadata[key].astype(str)
        if values.str.strip().eq("").any() or values.str.contains("\x1f", regex=False).any():
            raise ValueError(f"Metadata column {key!r} contains invalid group labels")
    groups = (
        metadata[args.celltype_key].astype(str)
        + "\x1f"
        + metadata[condition_key].astype(str)
    ).to_numpy()
    LOGGER.info(
        "Build within-cell-type circular KNN | cells=%d genes=%d K=%d",
        rna.shape[0],
        rna.shape[1],
        args.k,
    )
    neighbor_idx, neighbor_distance = build_within_group_circular_knn(
        phase_source,
        groups,
        args.k,
    )
    LOGGER.info("Pool RNA counts with an unweighted sparse matrix")
    rna_pooled = (build_pooler(neighbor_idx) @ rna).tocsr()
    if (not np.isfinite(rna_pooled.data).all() or
            not np.equal(rna_pooled.data, np.rint(rna_pooled.data)).all() or
            np.any(rna_pooled.data > 2**24)):
        raise ValueError("Pooled counts cannot be represented exactly in the float32 export")
    rna_pooled.eliminate_zeros()
    if umi_key is not None:
        totals = pd.to_numeric(metadata[umi_key]).to_numpy(dtype=np.float64)
        if not np.array_equal(rna_pooled.sum(axis=1).A1, totals + totals[neighbor_idx].sum(axis=1)):
            raise ValueError("Pooled RNA totals disagree with center and neighbor UMI totals")
    phase_pooled, kappa_pooled = uncertainty_weighted_pool_phase(
        phase_source, kappa, neighbor_idx
    )
    log_library_size = np.log1p(
        np.asarray(rna_pooled.sum(axis=1)).ravel().astype(np.float64)
    ).astype(np.float32)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.save(args.output_dir / "knn_neighbor_idx_sum.npy", neighbor_idx)
    np.save(args.output_dir / "knn_neighbor_dist_sum.npy", neighbor_distance)
    np.save(args.output_dir / "stage1_phases_pooled.npy", phase_pooled)
    np.save(args.output_dir / "stage1_kappa_pooled.npy", kappa_pooled)
    np.savez_compressed(
        args.output_dir / "phase_estimates_sum.npz",
        z_hat=phase_pooled,
        z_hat_source=phase_source,
        kappa_source=kappa,
        kappa_pooled=kappa_pooled,
        log_size_rna_pooled=log_library_size,
    )
    write_dense_npy(
        args.output_dir / "rna_counts_pooled.npy",
        rna_pooled,
        args.dense_row_chunk_size,
    )

    gene_axis_path = args.output_dir / "gene_names.txt"
    gene_axis_path.write_text("\n".join(genes) + "\n", encoding="utf-8")
    cell_axis_path = args.output_dir / "cell_ids.txt"
    cell_axis_path.write_text(
        "\n".join(metadata.index.astype(str)) + "\n", encoding="utf-8"
    )
    metadata_path = args.output_dir / "cell_metadata.csv"
    metadata_output = metadata.copy()
    if "cell_id" in metadata_output.columns:
        metadata_output = metadata_output.drop(columns=["cell_id"])
    metadata_output.insert(0, "cell_id", metadata.index.astype(str))
    metadata_output.to_csv(metadata_path, index=False, encoding="utf-8")

    group_counts = pd.Series(groups).value_counts().sort_index()
    input_records = {}
    for path in input_paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        input_records[str(path.resolve())] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    manifest = {
        "inputs": input_records,
        "cell_axis_verified": True,
        "schema_version": "1.1",
        "rna_orientation": orientation or ("cells_by_genes" if rna_h5ad else "inferred_rectangular"),
        "rna_umi_key": umi_key,
        "raw_and_pooled_umi_verified": umi_key is not None,
        "pooled_counts": file_record(args.output_dir / "rna_counts_pooled.npy"),
        "pooling_method": "within_cell_type_condition_unweighted_sum",
        "neighbor_definition": "K nearest neighbours excluding self",
        "phase_metric": "circular arc distance in radians",
        "phase_aggregation": "von_Mises_first_moment_mean_of_self_and_K_neighbours",
        "k": int(args.k),
        "pool_size": int(args.k + 1),
        "celltype_key": args.celltype_key,
        "condition_key": condition_key,
        "cell_type_counts": {
            str(name): int(count) for name, count in group_counts.items()
        },
        "n_cells": int(rna_pooled.shape[0]),
        "n_genes": int(rna_pooled.shape[1]),
        "input_mode": source_mode,
        "rna_source": str((rna_h5ad or rna_mtx).resolve()),
        "gene_names_file": str(gene_axis_path.resolve()),
        "cell_ids_file": str(cell_axis_path.resolve()),
        "cell_metadata_file": str(metadata_path.resolve()),
        "rna_pooled_nnz": int(rna_pooled.nnz),
        "rna_pooled_nonzero_fraction": float(
            rna_pooled.nnz / (rna_pooled.shape[0] * rna_pooled.shape[1])
        ),
        "pooled_atac_generated": False,
        "h5ad_generated": False,
        "dense_row_chunk_size": int(args.dense_row_chunk_size),
    }
    with (args.output_dir / "pooling_manifest.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    LOGGER.info("KNN pooling complete: %s", args.output_dir)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
