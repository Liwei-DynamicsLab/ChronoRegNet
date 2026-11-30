from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from chronoregnet.skeleton.builder import (
    _raw_prior,
    remove_self_loops,
    top_k_per_target,
    within_tf_percentile,
)
from chronoregnet.skeleton.config import load_config
from chronoregnet.skeleton.fimo import filter_meme
from chronoregnet.skeleton.providers import PriorEvidence, matrix_provider
from chronoregnet.skeleton.real_liver import BuildContext, _registered_columns


def _context() -> BuildContext:
    peaks = pd.DataFrame({
        "peak": ["chr1:0-10", "chr1:10-20", "chr1:20-30"],
        "chrom": ["chr1"] * 3,
        "start": [0, 10, 20],
        "end": [10, 20, 30],
        "midpoint": [5, 15, 25],
        "h5_feature_row": [0, 1, 2],
    })
    return BuildContext(
        peaks=peaks,
        peak_names=peaks["peak"].to_numpy(),
        gene_names=np.asarray(["TfA", "GeneB", "GeneC"]),
        tf_names=np.asarray(["TfA", "TfB"]),
        peak_gene_map=sp.csr_matrix([
            [1.0, 0.0, 0.1],
            [0.0, 1.0, 0.2],
            [0.5, 0.0, 1.0],
        ]),
        peak_support_count=np.asarray([2, 0, 3]),
        tf_detected_cells=np.asarray([10, 11]),
        registered_cells=12,
        audits={},
    )


def test_tf_peak_formula_uses_binary_accessibility_and_removes_self_loop():
    context = _context()
    evidence = PriorEvidence(
        kind="tf_peak",
        tf_names=context.tf_names,
        matrix=sp.csr_matrix([[1, 1, 0], [0, 1, 1]], dtype=np.float32),
        score_matrix=None,
        audit={},
    )
    raw = _raw_prior(context, evidence)
    expected = np.asarray([[0.0, 0.0, 0.1], [0.5, 0.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(raw.toarray(), expected)


def test_percentile_and_topk_are_deterministic_on_ties():
    raw = sp.csr_matrix([[5, 5, 1], [5, 4, 2], [5, 3, 3]], dtype=np.float32)
    normalized = within_tf_percentile(raw)
    assert normalized.min() > 0
    mask = raw.copy(); mask.data[:] = 1
    top = top_k_per_target(mask, raw, 2)
    assert top[:, 0].nonzero()[0].tolist() == [0, 1]
    assert np.diff(top.tocsc().indptr).max() == 2


def test_remove_self_loops_uses_names_not_axis_positions():
    matrix = sp.csr_matrix(np.ones((2, 3), dtype=np.float32))
    result = remove_self_loops(
        matrix,
        np.asarray(["GeneC", "TfA"]),
        np.asarray(["TfA", "GeneB", "GeneC"]),
    )
    assert result[0, 2] == 0
    assert result[1, 0] == 0
    assert result.nnz == 4


def test_custom_tf_gene_provider_reorders_axes_and_keeps_tf_subset(tmp_path: Path):
    matrix = sp.csr_matrix([
        [30, 10, 20],  # TfB in GeneC,TfA,GeneB order
        [3, 1, 2],     # TfA
    ], dtype=np.float32)
    sp.save_npz(tmp_path / "prior.npz", matrix)
    (tmp_path / "tfs.txt").write_text("TfB\nTfA\n", encoding="utf-8")
    (tmp_path / "genes.txt").write_text("GeneC\nTfA\nGeneB\n", encoding="utf-8")
    for name in ("peaks.csv", "target_genes.txt", "map.npz", "data.h5ad", "raw.h5", "meta.csv", "catalog.txt", "palette.json"):
        (tmp_path / name).touch()
    config_payload = {
        "schema_version": "1.0",
        "run_id": "fixture",
        "output_dir": str(tmp_path / "out"),
        "axes": {"peaks_csv": "peaks.csv", "gene_names": "target_genes.txt", "peak_gene_map": "map.npz"},
        "cohort": {"h5ad": "data.h5ad", "raw_h5": "raw.h5", "metadata_csv": "meta.csv"},
        "tf_catalog": {"path": "catalog.txt"},
        "prior": {"provider": "tf_gene_matrix", "matrix": "prior.npz", "tf_names": "tfs.txt", "gene_names": "genes.txt"},
        "candidate": {"accessibility_mode": "support_only", "allow_self_loops": False, "top_k_per_target": 20},
        "palette": "palette.json",
    }
    (tmp_path / "config.json").write_text(json.dumps(config_payload), encoding="utf-8")
    evidence = matrix_provider(load_config(tmp_path / "config.json"), _context())
    assert evidence.tf_names.tolist() == ["TfA", "TfB"]
    np.testing.assert_allclose(evidence.matrix.toarray(), [[1, 2, 3], [10, 20, 30]])


def test_meme_filter_supports_inferred_and_explicit_mapping(tmp_path: Path):
    meme = tmp_path / "source.meme"
    meme.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\n"
        "MOTIF MA0001.1 TfA\nletter-probability matrix: alength= 4 w= 1\n0.25 0.25 0.25 0.25\n\n"
        "MOTIF MA0002.1 AliasB\nletter-probability matrix: alength= 4 w= 1\n0.25 0.25 0.25 0.25\n",
        encoding="utf-8",
    )
    mapping = tmp_path / "mapping.csv"
    mapping.write_text("motif_id,tf\nMA0002.1,TfB\n", encoding="utf-8")
    destination = tmp_path / "filtered.meme"
    motif_map, audit = filter_meme(
        meme, np.asarray(["TfA", "TfB"]), destination, mapping_csv=mapping
    )
    # Explicit mappings do not disable exact-name inference for other motifs.
    assert motif_map["MA0001.1"] == ["TfA"]
    assert motif_map["MA0002.1"] == ["TfB"]
    assert audit["retained_tfs"] == 2


def test_registered_cohort_can_use_explicit_prefix_semantics(tmp_path: Path):
    metadata = pd.DataFrame(
        {"group": ["WT1", "WT2", "KO1"]}, index=["cell-a", "cell-b", "cell-c"]
    )
    metadata.to_csv(tmp_path / "meta.csv")
    for name in ("peaks.csv", "genes.txt", "map.npz", "data.h5ad", "raw.h5", "catalog.txt", "palette.json", "prior.npz", "tfs.txt"):
        (tmp_path / name).touch()
    payload = {
        "schema_version": "1.0", "run_id": "prefix", "output_dir": str(tmp_path / "out"),
        "axes": {"peaks_csv": "peaks.csv", "gene_names": "genes.txt", "peak_gene_map": "map.npz"},
        "cohort": {
            "h5ad": "data.h5ad", "raw_h5": "raw.h5", "metadata_csv": "meta.csv",
            "condition_column": "group", "condition_value": "WT", "condition_match": "prefix",
            "expected_registered_cells": 2,
        },
        "tf_catalog": {"path": "catalog.txt"},
        "prior": {"provider": "tf_peak_matrix", "matrix": "prior.npz", "tf_names": "tfs.txt", "peak_names": "peaks.csv"},
        "candidate": {"accessibility_mode": "support_only", "allow_self_loops": False},
        "palette": "palette.json",
    }
    (tmp_path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    columns, selected = _registered_columns(
        load_config(tmp_path / "config.json"), ["cell-c", "cell-a", "cell-b"]
    )
    assert columns.tolist() == [1, 2]
    assert selected.index.tolist() == ["cell-a", "cell-b"]
