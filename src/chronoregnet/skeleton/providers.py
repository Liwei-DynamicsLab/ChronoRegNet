"""Interchangeable, evidence-only TF prior providers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .config import SkeletonConfig
from .fimo import filter_meme, parse_fimo_chunks, run_fimo, write_peak_fasta
from .real_liver import BuildContext
from .util import validate_nonnegative


@dataclass(frozen=True)
class PriorEvidence:
    kind: str
    tf_names: np.ndarray
    matrix: sp.csr_matrix
    score_matrix: sp.csr_matrix | None
    audit: dict[str, object]


def _read_axis(path: Path) -> np.ndarray:
    values = np.asarray([line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                         if line.strip()], dtype=str)
    if len(values) == 0 or len(set(values)) != len(values):
        raise ValueError(f"axis must be non-empty and unique: {path}")
    return values


def _subset_rows(
    matrix: sp.csr_matrix,
    source: np.ndarray,
    requested: np.ndarray,
) -> tuple[sp.csr_matrix, np.ndarray]:
    source_index = {str(name): index for index, name in enumerate(source)}
    retained = np.asarray([str(name) for name in requested if str(name) in source_index], dtype=str)
    if len(retained) == 0:
        raise ValueError("custom prior TF axis has no overlap with the retained TF catalog")
    rows = np.asarray([source_index[str(name)] for name in retained], dtype=np.int64)
    return matrix[rows].tocsr(), retained


def _align_columns(
    matrix: sp.csr_matrix,
    source: np.ndarray,
    requested: np.ndarray,
    axis_name: str,
) -> sp.csr_matrix:
    source_index = {str(name): index for index, name in enumerate(source)}
    missing = [str(name) for name in requested if str(name) not in source_index]
    if missing:
        raise ValueError(f"custom prior lacks {len(missing)} required {axis_name}; examples={missing[:5]}")
    columns = np.asarray([source_index[str(name)] for name in requested], dtype=np.int64)
    return matrix[:, columns].tocsr()


def matrix_provider(config: SkeletonConfig, context: BuildContext) -> PriorEvidence:
    prior = config.raw["prior"]
    matrix = validate_nonnegative(sp.load_npz(config.prior_path("matrix")), "custom prior")
    source_tfs = _read_axis(config.prior_path("tf_names"))
    if matrix.shape[0] != len(source_tfs):
        raise ValueError("custom prior row count does not match tf_names")
    matrix, tf_names = _subset_rows(matrix, source_tfs, context.tf_names)
    if config.provider == "tf_peak_matrix":
        columns = _read_axis(config.prior_path("peak_names"))
        if matrix.shape[1] != len(columns):
            raise ValueError("TF-peak matrix column count does not match peak_names")
        matrix = _align_columns(matrix, columns, context.peak_names, "peaks")
        kind = "tf_peak"
    else:
        columns = _read_axis(config.prior_path("gene_names"))
        if matrix.shape[1] != len(columns):
            raise ValueError("TF-gene matrix column count does not match gene_names")
        matrix = _align_columns(matrix, columns, context.gene_names, "genes")
        kind = "tf_gene"
    return PriorEvidence(
        kind=kind,
        tf_names=tf_names,
        matrix=matrix,
        score_matrix=None,
        audit={
            "provider": config.provider,
            "input_shape": list(matrix.shape),
            "input_nnz": int(matrix.nnz),
            "evidence_semantics": str(prior.get("evidence_semantics", "nonnegative_support")),
        },
    )


def motif_provider(config: SkeletonConfig, context: BuildContext, output_dir: Path) -> PriorEvidence:
    prior = config.raw["prior"]
    motif_library = config.prior_path("motif_library")
    mapping_path = config.prior_path("motif_to_tf_map") if prior.get("motif_to_tf_map") else None
    filtered = output_dir / "filtered_motifs.meme"
    motif_to_tfs, filter_audit = filter_meme(
        motif_library, context.tf_names, filtered, mapping_csv=mapping_path
    )
    matched = np.asarray(filter_audit["matched_tf_names"], dtype=str)
    scanner = prior.get("scanner", {})
    genome_fasta = config.prior_path("genome_fasta")
    genome_fai = config.prior_path("genome_fai")
    peaks_bed, peak_fasta = write_peak_fasta(
        context.peaks,
        genome_fasta,
        output_dir,
        bedtools=str(scanner.get("bedtools_executable", "bedtools")),
    )
    chunk_paths, run_audit = run_fimo(
        filtered,
        peak_fasta,
        peaks_bed,
        genome_fasta,
        genome_fai,
        output_dir,
        fimo=str(scanner.get("fimo_executable", "fimo")),
        prescan_pvalue=float(scanner.get("prescan_pvalue", 1e-3)),
        motifs_per_chunk=int(scanner.get("motifs_per_chunk", 1)),
        retries=int(scanner.get("retries", 3)),
    )
    motif_matrix, score_matrix, parse_audit = parse_fimo_chunks(
        chunk_paths,
        motif_to_tfs,
        matched,
        context.peak_names,
        site_pvalue=float(scanner.get("site_pvalue", 1e-4)),
        logp_cap=float(scanner.get("logp_cap", 50.0)),
    )
    return PriorEvidence(
        kind="tf_peak",
        tf_names=matched,
        matrix=motif_matrix,
        score_matrix=score_matrix,
        audit={
            "provider": "motif_scan",
            "motif_library_preset": prior.get("preset", "custom"),
            "filter": filter_audit,
            "scanner": run_audit,
            "parse": parse_audit,
        },
    )


def build_prior(config: SkeletonConfig, context: BuildContext, output_dir: Path) -> PriorEvidence:
    if config.provider == "motif_scan":
        return motif_provider(config, context, output_dir)
    return matrix_provider(config, context)
