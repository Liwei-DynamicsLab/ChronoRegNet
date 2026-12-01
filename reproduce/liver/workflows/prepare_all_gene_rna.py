#!/usr/bin/env python3
"""Prepare the all-eligible-gene real-liver RNA input for CircaGRN Stage2.

ClockVAE phase estimates and the
accepted within-cell-type KNN neighbour graph are reused, while RNA is read
again from the registered raw 10x HDF5 without an HVG rank or feature-count
cap. The pooled dense output is written in gene blocks to bound memory use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from html import escape
from datetime import datetime
from pathlib import Path
from typing import Iterable

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from PIL import Image, ImageDraw, ImageFont


CANONICAL_CHROMOSOMES = {f"chr{i}" for i in range(1, 20)} | {"chrX", "chrY"}
CLOCK_REPORT_GENES = ("Clock", "Arntl", "Cry1", "Cry2")


def decode(values: Iterable[object]) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in values]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest().upper()


def file_record(path: Path) -> dict[str, object]:
    return {
        "path": path.name,
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def unique_gene_mapping(
    feature_names: list[str], feature_types: list[str]
) -> tuple[list[str], np.ndarray]:
    """Map raw HDF5 feature rows to first-occurrence unique RNA symbols."""

    unique: list[str] = []
    lookup: dict[str, int] = {}
    row_to_unique = np.full(len(feature_names), -1, dtype=np.int32)
    for row, (name, feature_type) in enumerate(zip(feature_names, feature_types)):
        if feature_type != "Gene Expression" or not name:
            continue
        if name not in lookup:
            lookup[name] = len(unique)
            unique.append(name)
        row_to_unique[row] = lookup[name]
    if not unique:
        raise ValueError("raw HDF5 contains no Gene Expression features")
    return unique, row_to_unique


def extract_registered_rna(
    matrix: h5py.Group,
    selected_columns: np.ndarray,
    row_to_unique: np.ndarray,
    n_unique_genes: int,
    *,
    chunk_cells: int,
) -> sp.csr_matrix:
    """Extract registered cells x unique genes without loading raw ATAC."""

    if chunk_cells < 1:
        raise ValueError("chunk_cells must be positive")
    if not np.all(selected_columns[:-1] < selected_columns[1:]):
        raise ValueError("registered HDF5 columns must be strictly increasing")
    indptr = np.asarray(matrix["indptr"][:], dtype=np.int64)
    indices_ds = matrix["indices"]
    data_ds = matrix["data"]
    n_h5_cells = int(matrix["shape"][1])
    chunks: list[sp.csr_matrix] = []
    processed = 0
    for source_start in range(0, n_h5_cells, chunk_cells):
        source_stop = min(source_start + chunk_cells, n_h5_cells)
        left_cell = int(np.searchsorted(selected_columns, source_start, side="left"))
        right_cell = int(np.searchsorted(selected_columns, source_stop, side="left"))
        columns = selected_columns[left_cell:right_cell]
        if len(columns) == 0:
            continue
        data_start = int(indptr[source_start])
        data_stop = int(indptr[source_stop])
        block_indices = np.asarray(indices_ds[data_start:data_stop], dtype=np.int64)
        block_data = np.asarray(data_ds[data_start:data_stop], dtype=np.float32)
        out_rows: list[np.ndarray] = []
        out_cols: list[np.ndarray] = []
        out_data: list[np.ndarray] = []
        for local_row, column in enumerate(columns):
            left = int(indptr[int(column)]) - data_start
            right = int(indptr[int(column) + 1]) - data_start
            mapped = row_to_unique[block_indices[left:right]]
            keep = mapped >= 0
            if np.any(keep):
                out_rows.append(np.full(int(keep.sum()), local_row, dtype=np.int32))
                out_cols.append(mapped[keep])
                out_data.append(block_data[left:right][keep])
        if out_data:
            block = sp.coo_matrix(
                (np.concatenate(out_data),
                 (np.concatenate(out_rows), np.concatenate(out_cols))),
                shape=(len(columns), n_unique_genes), dtype=np.float32,
            ).tocsr()
            block.sum_duplicates()
            block.eliminate_zeros()
        else:
            block = sp.csr_matrix((len(columns), n_unique_genes), dtype=np.float32)
        chunks.append(block)
        processed += len(columns)
        if processed == len(selected_columns) or processed % 1000 < len(columns):
            print(
                f"RNA extraction: {processed:,}/{len(selected_columns):,} cells",
                flush=True,
            )
    if processed != len(selected_columns):
        raise RuntimeError(
            f"registered RNA extraction processed {processed} cells; "
            f"expected {len(selected_columns)}"
        )
    result = sp.vstack(chunks, format="csr", dtype=np.float32)
    if result.shape != (len(selected_columns), n_unique_genes):
        raise RuntimeError(f"unexpected extracted RNA shape: {result.shape}")
    if np.any(result.data < 0) or not np.isfinite(result.data).all():
        raise ValueError("RNA counts contain negative or non-finite values")
    if not np.equal(result.data, np.rint(result.data)).all():
        raise ValueError("RNA input is not raw integer count data")
    return result


def build_pooler(neighbor_idx: np.ndarray) -> sp.csr_matrix:
    neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
    if neighbor_idx.ndim != 2:
        raise ValueError("neighbor_idx must be two-dimensional")
    n_cells, k = neighbor_idx.shape
    if np.any(neighbor_idx < 0) or np.any(neighbor_idx >= n_cells):
        raise ValueError("neighbor_idx contains out-of-range values")
    if np.any(neighbor_idx == np.arange(n_cells)[:, None]):
        raise ValueError("neighbor_idx contains self neighbours")
    rows = np.concatenate((
        np.arange(n_cells, dtype=np.int32),
        np.repeat(np.arange(n_cells, dtype=np.int32), k),
    ))
    columns = np.concatenate((
        np.arange(n_cells, dtype=np.int32),
        neighbor_idx.reshape(-1).astype(np.int32, copy=False),
    ))
    pooler = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)),
        shape=(n_cells, n_cells), dtype=np.float32,
    )
    pooler.sum_duplicates()
    if not np.all(np.asarray(pooler.sum(axis=1)).ravel() == k + 1):
        raise RuntimeError("each pooling row must contain self plus K neighbours")
    return pooler


def pool_to_memmap(
    rna: sp.csr_matrix,
    neighbor_idx: np.ndarray,
    output_path: Path,
    *,
    gene_block_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Write pooled counts in gene blocks and return raw/pooled libraries."""

    if gene_block_size < 1:
        raise ValueError("gene_block_size must be positive")
    pooler = build_pooler(neighbor_idx)
    output = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float32, shape=rna.shape
    )
    pooled_library = np.zeros(rna.shape[0], dtype=np.float64)
    for start in range(0, rna.shape[1], gene_block_size):
        stop = min(start + gene_block_size, rna.shape[1])
        pooled = (pooler @ rna[:, start:stop]).tocsr()
        if not np.equal(pooled.data, np.rint(pooled.data)).all():
            raise RuntimeError("pooled RNA contains non-integer values")
        dense = pooled.toarray().astype(np.float32, copy=False)
        output[:, start:stop] = dense
        pooled_library += dense.sum(axis=1, dtype=np.float64)
        output.flush()
        print(f"KNN pooled export: {stop:,}/{rna.shape[1]:,} genes", flush=True)
    del output
    raw_library = np.asarray(rna.sum(axis=1)).ravel().astype(np.float64)
    return raw_library, pooled_library


def load_tss_genes(path: Path) -> set[str]:
    table = pd.read_csv(
        path, sep="\t", header=None,
        names=["chrom", "start", "end", "gene", "score", "strand"],
    )
    return set(table.loc[table["chrom"].isin(CANONICAL_CHROMOSOMES), "gene"].astype(str))


def create_visual_bundle(
    output: Path,
    gene_audit: pd.DataFrame,
    cell_source: pd.DataFrame,
    counts: dict[str, int],
    *,
    palette_path: Path,
    inputs: dict[str, object],
    parameters: dict[str, object],
) -> None:
    visual = output / "visualization"
    visual.mkdir(exist_ok=True)
    gene_source = gene_audit.copy()
    gene_source.insert(0, "record_type", "gene")
    cell_table = cell_source.copy()
    cell_table.insert(0, "record_type", "cell")
    source = pd.concat((gene_source, cell_table), ignore_index=True, sort=False)
    source.to_csv(visual / "source_data.csv", index=False)

    palette_document = json.loads(palette_path.read_text(encoding="utf-8"))
    palette = palette_document["palette"]
    width, height = 3000, 990
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    from matplotlib.font_manager import FontProperties, findfont
    font_path = Path(findfont(FontProperties(family=["Arial", "Helvetica", "DejaVu Sans"])))
    bold_path = Path(findfont(FontProperties(family=["Arial", "Helvetica", "DejaVu Sans"], weight="bold")))
    font = ImageFont.truetype(str(font_path), 32)
    small = ImageFont.truetype(str(font_path), 27)
    title_font = ImageFont.truetype(str(bold_path), 39)
    svg: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="10in" height="3.3in" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
    ]

    def text_item(x: float, y: float, value: str, *, bold: bool = False,
                  anchor: str = "la", fill: str = "#222222", size: int = 32) -> None:
        active = title_font if bold else (small if size <= 27 else font)
        draw.text((x, y), value, font=active, fill=fill, anchor=anchor)
        svg_anchor = {"la": "start", "ma": "middle", "ra": "end"}.get(anchor, "start")
        svg.append(
            f'<text x="{x:.1f}" y="{y + size:.1f}" text-anchor="{svg_anchor}" '
            f'font-family="Arial,Helvetica,sans-serif" font-size="{size}" '
            f'font-weight="{"700" if bold else "400"}" fill="{fill}">{escape(value)}</text>'
        )

    def line_item(x1: float, y1: float, x2: float, y2: float, *,
                  fill: str = "#222222", stroke: int = 4, dashed: bool = False) -> None:
        draw.line((x1, y1, x2, y2), fill=fill, width=stroke)
        dash = ' stroke-dasharray="14 10"' if dashed else ""
        svg.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{fill}" stroke-width="{stroke}"{dash}/>'
        )

    def rect_item(x1: float, y1: float, x2: float, y2: float, fill: str,
                  *, outline: str | None = None, stroke: int = 3) -> None:
        draw.rectangle((x1, y1, x2, y2), fill=fill, outline=outline, width=stroke)
        border = f' stroke="{outline}" stroke-width="{stroke}"' if outline else ""
        svg.append(
            f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{x2-x1:.1f}" height="{y2-y1:.1f}" '
            f'fill="{fill}"{border}/>'
        )

    panels = [(120, 900), (1090, 1870), (2060, 2880)]
    top, bottom = 145, 790
    labels = ["Unique RNA", "Detected", "TSS mapped", "Final eligible"]
    values = [counts["unique_rna_genes"], counts["detected_at_threshold"],
              counts["detected_and_tss"], counts["final_eligible_genes"]]
    colors = [palette["C6"], palette["C4"], palette["C5"], palette["C3"]]
    x0, x1 = panels[0]
    text_item(x0, 55, "a  Result-blind target-gene gate", bold=True, size=39)
    line_item(x0, top, x0, bottom)
    line_item(x0, bottom, x1, bottom)
    maximum = max(values) * 1.08
    for index, (label, value, color) in enumerate(zip(labels, values, colors)):
        center = x0 + 115 + index * 185
        bar_top = bottom - (bottom - top) * value / maximum
        rect_item(center - 58, bar_top, center + 58, bottom, color)
        text_item(center, bar_top - 45, f"{value:,}", anchor="ma", size=27)
        text_item(center, bottom + 28, label, anchor="ma", size=27)
    text_item(x0 - 20, top - 10, f"{int(maximum):,}", anchor="ra", size=27)
    text_item(x0 - 20, bottom - 18, "0", anchor="ra", size=27)

    x0, x1 = panels[1]
    text_item(x0, 55, "b  Expression support", bold=True, size=39)
    final_mask = gene_audit["final_eligible"].map(
        lambda value: value is True or str(value).casefold() == "true"
    )
    detected_values = gene_audit.loc[final_mask, "detected_cells"].astype(float).to_numpy()
    log_detected = np.log10(np.maximum(detected_values, 1.0))
    histogram, edges = np.histogram(log_detected, bins=30)
    line_item(x0, top, x0, bottom)
    line_item(x0, bottom, x1, bottom)
    hist_max = max(int(histogram.max()), 1)
    bin_width = (x1 - x0) / len(histogram)
    for index, value in enumerate(histogram):
        left = x0 + index * bin_width
        bar_top = bottom - (bottom - top) * int(value) / (hist_max * 1.05)
        rect_item(left, bar_top, left + bin_width + 1, bottom, palette["C3"])
    text_item((x0 + x1) / 2, bottom + 33, "Detected registered WT cells (log10)", anchor="ma", size=27)
    text_item(x0, bottom + 78, f"gate = {parameters['min_detected_cells']} cells", size=27,
              fill=palette["C2"])
    for tick in range(1, 5):
        if edges[0] <= tick <= edges[-1]:
            tick_x = x0 + (x1 - x0) * (tick - edges[0]) / (edges[-1] - edges[0])
            line_item(tick_x, bottom, tick_x, bottom + 10, stroke=3)
            text_item(tick_x, bottom + 12, str(tick), anchor="ma", size=27)
    text_item(x0 - 20, top - 10, f"{hist_max:,}", anchor="ra", size=27)
    text_item(x0 - 20, bottom - 18, "0", anchor="ra", size=27)

    x0, x1 = panels[2]
    text_item(x0, 55, "c  All-gene pooled RNA", bold=True, size=39)
    line_item(x0, top, x0, bottom)
    line_item(x0, bottom, x1, bottom)
    ordered_ct = list(dict.fromkeys(cell_source["cell_type"].astype(str)))
    summaries: list[tuple[float, float, float]] = []
    for ct in ordered_ct:
        values_ct = np.log1p(
            cell_source.loc[cell_source["cell_type"].astype(str) == ct,
                            "pooled_library_size"].astype(float).to_numpy()
        )
        summaries.append(tuple(np.quantile(values_ct, [0.25, 0.5, 0.75])))
    ymax = max(q3 for _, _, q3 in summaries) * 1.08
    short_labels = {
        "Endothelial": "Endo", "Fibroblasts": "Fib",
        "Hep.CV": "Hep.CV", "Hep.PV": "Hep.PV", "Kupffer cells": "Kupffer",
        "Lymphocytes": "Lymph", "Cholangiocytes": "Cholang",
    }
    for index, (ct, (q1, median, q3)) in enumerate(zip(ordered_ct, summaries)):
        center = x0 + (index + 0.5) * (x1 - x0) / len(ordered_ct)
        y1 = bottom - (bottom - top) * q1 / ymax
        ym = bottom - (bottom - top) * median / ymax
        y3 = bottom - (bottom - top) * q3 / ymax
        line_item(center, y3, center, y1, fill=palette["C4"], stroke=8)
        rect_item(center - 42, y3, center + 42, y1, palette["C4"], outline="#333333", stroke=3)
        line_item(center - 42, ym, center + 42, ym, fill="#222222", stroke=5)
        text_item(center, bottom + 30, short_labels.get(ct, ct), anchor="ma", size=27)
    text_item(x0 - 20, top - 10, f"{ymax:.1f}", anchor="ra", size=27)
    text_item(x0 - 20, bottom - 18, "0", anchor="ra", size=27)
    text_item((x0 + x1) / 2, bottom + 80, "log(1 + pooled library size); boxes show IQR", anchor="ma", size=27)

    image.save(visual / "checkpoint_figure.png", dpi=(300, 300))
    image.save(visual / "checkpoint_figure.pdf", resolution=300.0)
    svg.append("</svg>")
    (visual / "checkpoint_figure.svg").write_text("\n".join(svg), encoding="utf-8")

    figure_manifest = {
        "schema_version": "1.0",
        "scientific_claim": (
            "CircaGRN Stage2 RNA was rebuilt from the registered raw liver HDF5 "
            "on an all-eligible-gene axis without HVG ranking or a 2,000-gene cap, "
            "using the accepted ClockVAE phase and KNN neighbour graph."
        ),
        "supported_decision": "PASS_NUMERIC_PENDING_MANUAL_VISUAL_REVIEW",
        "inputs": inputs,
        "parameters": parameters,
        "palette_version": palette_document["palette_version"],
        "plotting_code": file_record(Path(__file__)),
        "source_data_sha256": sha256_file(visual / "source_data.csv"),
        "exports": {
            name: file_record(visual / name)
            for name in ("checkpoint_figure.pdf", "checkpoint_figure.svg", "checkpoint_figure.png")
        },
    }
    atomic_json(visual / "figure_manifest.json", figure_manifest)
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
        "# All-gene Stage2 RNA checkpoint decision\n\n"
        "**PASS for numeric and structural gates; manual figure review pending.**\n\n"
        "The final target axis uses a detection/TSS/peak-map eligibility gate only. "
        "No HVG ranking, ZT, cell type contrast, predicted phase, Stage2 weight, or "
        "ground truth was used to choose genes.\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build all-eligible-gene real-liver RNA/KNN input for CircaGRN Stage2"
    )
    parser.add_argument("--raw-h5", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--accepted-knn-dir", type=Path, required=True)
    parser.add_argument("--canonical-peaks-csv", type=Path, required=True)
    parser.add_argument("--tss-bed", type=Path, required=True)
    parser.add_argument("--tf-catalog", type=Path, required=True)
    parser.add_argument("--palette", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-detected-cells", type=int, default=10)
    parser.add_argument("--tss-window-bp", type=int, default=500_000)
    parser.add_argument("--tss-decay-bp", type=float, default=100_000.0)
    parser.add_argument("--h5-cell-chunk", type=int, default=256)
    parser.add_argument("--pool-gene-block", type=int, default=256)
    parser.add_argument("--expected-cells", type=int, default=20_753)
    parser.add_argument("--run", action="store_true")
    return parser.parse_args()


def run(args: argparse.Namespace) -> Path:
    required = [args.raw_h5, args.metadata_csv, args.canonical_peaks_csv,
                args.tss_bed, args.tf_catalog, args.palette]
    accepted_names = ["cell_ids.txt", "cell_metadata.csv", "knn_neighbor_idx_sum.npy",
                      "knn_neighbor_dist_sum.npy", "stage1_phases_pooled.npy",
                      "stage1_kappa_pooled.npy", "KNN_ACCEPTANCE.json"]
    required.extend(args.accepted_knn_dir / name for name in accepted_names)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing required inputs:\n" + "\n".join(missing))
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output_dir}")
    if args.min_detected_cells < 1:
        raise ValueError("min_detected_cells must be positive")

    cell_ids = read_lines(args.accepted_knn_dir / "cell_ids.txt")
    if len(cell_ids) != args.expected_cells or len(set(cell_ids)) != len(cell_ids):
        raise ValueError("accepted KNN cell axis is not the expected unique cohort")
    metadata = pd.read_csv(args.metadata_csv, index_col=0)
    metadata = metadata[metadata["group"].astype(str).str.startswith("WT")].copy()
    if metadata.index.astype(str).tolist() != cell_ids:
        raise ValueError("registered WT metadata order differs from accepted KNN cell axis")
    accepted_metadata = pd.read_csv(args.accepted_knn_dir / "cell_metadata.csv")
    accepted_ids = accepted_metadata["cell_id"].astype(str).tolist()
    if accepted_ids != cell_ids:
        raise ValueError("accepted KNN metadata is not aligned with its cell axis")

    neighbor_idx = np.load(args.accepted_knn_dir / "knn_neighbor_idx_sum.npy")
    neighbor_distance = np.load(args.accepted_knn_dir / "knn_neighbor_dist_sum.npy")
    phase = np.load(args.accepted_knn_dir / "stage1_phases_pooled.npy")
    kappa = np.load(args.accepted_knn_dir / "stage1_kappa_pooled.npy")
    if neighbor_idx.shape[0] != len(cell_ids) or phase.shape != (len(cell_ids),) \
            or kappa.shape != (len(cell_ids),):
        raise ValueError("accepted KNN/phase arrays do not match the registered cell axis")
    build_pooler(neighbor_idx)

    args.output_dir.mkdir(parents=True)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    atomic_json(args.output_dir / "RUNNING.json", {
        "status": "RUNNING", "started_at": started,
        "execution": "registered_local_environment",
        "operation": "real_liver_all_eligible_gene_stage2_rna",
    })
    input_records = {path.name: file_record(path) for path in required}
    try:
        with h5py.File(args.raw_h5, "r") as handle:
            matrix = handle["matrix"]
            barcodes = decode(matrix["barcodes"][:])
            barcode_to_column = {barcode: index for index, barcode in enumerate(barcodes)}
            absent = [barcode for barcode in cell_ids if barcode not in barcode_to_column]
            if absent:
                raise ValueError(f"registered cells absent from raw HDF5: {absent[:5]}")
            selected_columns = np.asarray(
                [barcode_to_column[barcode] for barcode in cell_ids], dtype=np.int64
            )
            features = matrix["features"]
            feature_names = decode(features["name"][:])
            feature_types = decode(features["feature_type"][:])
            unique_genes, row_to_unique = unique_gene_mapping(feature_names, feature_types)
            rna_all = extract_registered_rna(
                matrix, selected_columns, row_to_unique, len(unique_genes),
                chunk_cells=args.h5_cell_chunk,
            )

        detected = np.bincount(rna_all.indices, minlength=len(unique_genes)).astype(np.int64)
        total_counts = np.bincount(
            rna_all.indices, weights=rna_all.data, minlength=len(unique_genes)
        ).astype(np.float64)
        tss_genes = load_tss_genes(args.tss_bed)
        preliminary = np.asarray([
            detected[index] >= args.min_detected_cells and gene in tss_genes
            for index, gene in enumerate(unique_genes)
        ], dtype=bool)
        preliminary_genes = np.asarray(unique_genes, dtype=str)[preliminary]

        from chronoregnet.skeleton.real_liver import rebuild_peak_gene_map

        peaks = pd.read_csv(args.canonical_peaks_csv)
        peak_gene_map, preliminary_map_audit = rebuild_peak_gene_map(
            peaks, preliminary_genes, args.tss_bed,
            window_bp=args.tss_window_bp, decay_bp=args.tss_decay_bp,
        )
        has_peak = np.diff(peak_gene_map.tocsc().indptr) > 0
        final_genes = preliminary_genes[has_peak]
        peak_gene_map = peak_gene_map[:, has_peak].tocsr()
        preliminary_indices = np.flatnonzero(preliminary)
        final_indices = preliminary_indices[has_peak]
        rna = rna_all[:, final_indices].tocsr()
        del rna_all
        if np.any(np.diff(peak_gene_map.tocsc().indptr) == 0):
            raise RuntimeError("final target axis contains an empty peak-gene column")
        missing_clock = [gene for gene in CLOCK_REPORT_GENES if gene not in set(final_genes)]
        if missing_clock:
            raise ValueError(f"required clock-report genes failed eligibility: {missing_clock}")

        peak_mapped = np.zeros(len(unique_genes), dtype=bool)
        peak_mapped[preliminary_indices] = has_peak
        final_eligible = np.zeros(len(unique_genes), dtype=bool)
        final_eligible[final_indices] = True
        gene_audit = pd.DataFrame({
            "gene": unique_genes,
            "detected_cells": detected,
            "total_raw_counts": total_counts,
            "passes_detection": detected >= args.min_detected_cells,
            "tss_available": [gene in tss_genes for gene in unique_genes],
            "peak_mapped_within_window": peak_mapped,
            "final_eligible": final_eligible,
        })
        gene_audit["final_rank"] = pd.Series(
            np.arange(1, len(final_genes) + 1), index=final_genes
        ).reindex(gene_audit["gene"]).to_numpy()
        gene_audit.to_csv(args.output_dir / "gene_axis_audit.csv", index=False)
        pd.Series(final_genes).to_csv(
            args.output_dir / "gene_names.txt", index=False, header=False
        )
        sp.save_npz(args.output_dir / "peak_gene_map.npz", peak_gene_map)
        preliminary_map_audit.loc[has_peak].to_csv(
            args.output_dir / "peak_gene_map_audit.csv", index=False
        )

        var = gene_audit.loc[final_indices, ["detected_cells", "total_raw_counts"]].copy()
        var.index = pd.Index(final_genes, name="gene")
        obs = accepted_metadata.set_index("cell_id", drop=False).copy()
        adata = ad.AnnData(X=rna, obs=obs, var=var)
        adata.uns["stage2_gene_axis_contract"] = {
            "selection": "detected cells + canonical mm10 TSS + at least one peak within window",
            "hvg_ranking_used": False,
            "feature_count_cap_used": False,
            "min_detected_cells": args.min_detected_cells,
            "tss_window_bp": args.tss_window_bp,
            "source": "registered raw 10x HDF5",
        }
        h5ad_path = args.output_dir / "adata_stage2_real_liver_all_gene_wt_v1.h5ad"
        adata.write_h5ad(h5ad_path, compression="gzip")
        del adata

        raw_library, pooled_library = pool_to_memmap(
            rna, neighbor_idx, args.output_dir / "rna_counts_pooled.npy",
            gene_block_size=args.pool_gene_block,
        )
        del rna
        for name in ("cell_ids.txt", "cell_metadata.csv", "knn_neighbor_idx_sum.npy",
                     "knn_neighbor_dist_sum.npy", "stage1_phases_pooled.npy",
                     "stage1_kappa_pooled.npy"):
            shutil.copy2(args.accepted_knn_dir / name, args.output_dir / name)

        tf_catalog = set(read_lines(args.tf_catalog))
        tf_overlap = [gene for gene in final_genes if gene in tf_catalog]
        counts = {
            "registered_cells": len(cell_ids),
            "raw_h5_gene_expression_rows": sum(x == "Gene Expression" for x in feature_types),
            "unique_rna_genes": len(unique_genes),
            "detected_at_threshold": int(np.sum(detected >= args.min_detected_cells)),
            "detected_and_tss": int(preliminary.sum()),
            "final_eligible_genes": len(final_genes),
            "tf_catalog_overlap": len(tf_overlap),
            "peaks": len(peaks),
            "peak_gene_links": int(peak_gene_map.nnz),
        }
        parameters = {
            "min_detected_cells": args.min_detected_cells,
            "tss_window_bp": args.tss_window_bp,
            "tss_decay_bp": args.tss_decay_bp,
            "h5_cell_chunk": args.h5_cell_chunk,
            "pool_gene_block": args.pool_gene_block,
            "k": int(neighbor_idx.shape[1]),
            "pool_size": int(neighbor_idx.shape[1] + 1),
            "hvg_ranking_used": False,
            "feature_count_cap_used": False,
            "result_blind_fields_excluded": [
                "cell_type_contrast", "ZT", "predicted_phase", "Stage2_weights", "ground_truth"
            ],
        }
        cell_source = pd.DataFrame({
            "cell_id": cell_ids,
            "cell_type": accepted_metadata["celltype"].astype(str),
            "raw_library_size": raw_library,
            "pooled_library_size": pooled_library,
        })
        create_visual_bundle(
            args.output_dir, gene_audit, cell_source, counts,
            palette_path=args.palette, inputs=input_records, parameters=parameters,
        )
        completed = datetime.now().astimezone().isoformat(timespec="seconds")
        manifest = {
            "schema_version": "1.0",
            "artifact": "real_liver_all_eligible_gene_stage2_rna",
            "status": "PASS_NUMERIC_PENDING_MANUAL_VISUAL_REVIEW",
            "started_at": started,
            "completed_at": completed,
            "execution": "registered_local_environment",
            "counts": counts,
            "parameters": parameters,
            "inputs": input_records,
            "outputs": {
                name: file_record(args.output_dir / name)
                for name in ("gene_names.txt", "gene_axis_audit.csv", "peak_gene_map.npz",
                             "peak_gene_map_audit.csv", h5ad_path.name,
                             "rna_counts_pooled.npy", "knn_neighbor_idx_sum.npy",
                             "stage1_phases_pooled.npy", "stage1_kappa_pooled.npy")
            },
        }
        atomic_json(args.output_dir / "pooling_manifest.json", manifest)
        output_hashes = {
            path.relative_to(args.output_dir).as_posix(): file_record(path)
            for path in sorted(args.output_dir.rglob("*"))
            if path.is_file() and path.name not in {"RUNNING.json", "output_hashes.json", "COMPLETED.json"}
        }
        atomic_json(args.output_dir / "output_hashes.json", output_hashes)
        atomic_json(args.output_dir / "COMPLETED.json", {
            "status": "PASS_NUMERIC_PENDING_MANUAL_VISUAL_REVIEW",
            "completed_at": completed,
            "n_cells": len(cell_ids),
            "n_genes": len(final_genes),
            "pooled_rna_sha256": sha256_file(args.output_dir / "rna_counts_pooled.npy"),
            "gene_axis_sha256": sha256_file(args.output_dir / "gene_names.txt"),
        })
        (args.output_dir / "RUNNING.json").unlink()
        print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)
        print(f"PASS: {args.output_dir}", flush=True)
        return args.output_dir
    except BaseException as exc:
        atomic_json(args.output_dir / "FAILED.json", {
            "status": "FAIL", "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "exception_type": type(exc).__name__, "message": str(exc),
        })
        raise


if __name__ == "__main__":
    args = parse_args()
    from common import CONFIGS, verify_registry, verify
    registered = json.loads((CONFIGS / "all_gene_raw_inputs.json").read_text())
    records = [verify(getattr(args, key), value) for key, value in registered.items()]
    verify_registry(args.accepted_knn_dir, CONFIGS / "knn_input_files.json")
    if (args.min_detected_cells, args.tss_window_bp, args.tss_decay_bp,
            args.h5_cell_chunk, args.pool_gene_block, args.expected_cells) != (10, 500000, 100000., 256, 256, 20753):
        raise ValueError("Selected all-gene preparation parameters must remain frozen")
    if args.run:
        run(args)
    else:
        print(json.dumps({"status":"ALL_GENE_INPUT_CHECKS_PASS", "inputs":records, "executed":False}, indent=2))
