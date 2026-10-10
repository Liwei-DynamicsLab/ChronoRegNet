"""Contract tests for the read-only real-liver preflight."""

from __future__ import annotations

import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from preflight import INPUTS, PreflightError, inspect_inputs, main


class PreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, *, genes=None, rna=None, atac=None, scaler=None, obs=None):
        genes = genes if genes is not None else [f"Gene{i:04d}" for i in range(2000)]
        rna = rna if rna is not None else np.zeros((4, 2000), dtype=np.float32)
        atac = atac if atac is not None else np.zeros((4, 2000), dtype=np.float32)
        if obs is None:
            obs = pd.DataFrame(
                {
                    "split": pd.Categorical(["train", "train", "val", "val"]),
                    "ZT_num": [2, 6, 10, 14],
                    "ct_label": [0, 0, 1, 1],
                    "condition_id": [0, 0, 0, 0],
                },
                index=[f"cell{i}" for i in range(4)],
            )
        adata = ad.AnnData(
            X=np.zeros((4, 2000), dtype=np.float32),
            obs=obs,
            var=pd.DataFrame(index=genes),
        )
        adata.obsm["X_rna_scaled"] = rna
        adata.obsm["X_atac_scaled"] = atac
        paths = {role: self.root / Path(logical).name for role, logical in INPUTS.items()}
        adata.write_h5ad(paths["h5ad"])
        paths["gene_names"].write_text("\n".join(genes) + "\n", encoding="utf-8")
        one = np.ones(2000, dtype=np.float32)
        zero = np.zeros(2000, dtype=np.float32)
        values = {
            "rna_mean": zero,
            "rna_scale": one,
            "gene_activity_mean": zero,
            "gene_activity_scale": one,
        }
        if scaler:
            values.update(scaler)
        np.savez(paths["scalers"], **values)
        records = {}
        for role, path in paths.items():
            records[role] = {
                "relative_path": INPUTS[role],
                "size_bytes": str(path.stat().st_size),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        return paths, records

    def assert_rejected(self, code, **fixture_options):
        paths, records = self.fixture(**fixture_options)
        with self.assertRaisesRegex(PreflightError, code):
            inspect_inputs(paths, records, selected=False)

    def test_valid_four_cell_fixture(self):
        paths, records = self.fixture()
        report = inspect_inputs(paths, records, selected=False)
        self.assertEqual(report["status"], "TECHNICAL_PREFLIGHT_ONLY")
        self.assertEqual(report["axes"]["cells"], 4)
        self.assertEqual(report["axes"]["rna_features"], 2000)
        self.assertFalse(report["next_stage_authorized"])
        self.assertFalse(report["formal_stage_visualization_pass"])
        self.assertNotIn(str(self.root), str(report))

    def test_missing_report_parent_is_a_clean_failure(self):
        report = self.root / "missing" / "report.json"
        arguments = [
            "preflight.py",
            "--h5ad",
            str(self.root / "a.h5ad"),
            "--gene-names",
            str(self.root / "genes.txt"),
            "--scalers",
            str(self.root / "scalers.npz"),
            "--report",
            str(report),
        ]
        stderr = io.StringIO()
        with patch.object(sys, "argv", arguments), contextlib.redirect_stderr(stderr):
            self.assertEqual(main(), 2)
        self.assertIn("REPORT_PARENT_MISSING", stderr.getvalue())
        self.assertNotIn(str(self.root), stderr.getvalue())
        self.assertFalse(report.exists())

    def test_hash_mismatch(self):
        paths, records = self.fixture()
        records["h5ad"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(PreflightError, "HASH_MISMATCH_H5AD"):
            inspect_inputs(paths, records, selected=False)

    def test_selected_cell_count_cannot_use_fixture(self):
        paths, records = self.fixture()
        with self.assertRaisesRegex(PreflightError, "SELECTED_CELL_COUNT_MISMATCH"):
            inspect_inputs(paths, records, selected=True)

    def test_gene_axis_mismatch(self):
        genes = [f"Gene{i:04d}" for i in range(2000)]
        paths, records = self.fixture(genes=genes)
        paths["gene_names"].write_text("\n".join(reversed(genes)) + "\n", encoding="utf-8")
        records["gene_names"]["size_bytes"] = str(paths["gene_names"].stat().st_size)
        records["gene_names"]["sha256"] = hashlib.sha256(
            paths["gene_names"].read_bytes()
        ).hexdigest()
        with self.assertRaisesRegex(PreflightError, "GENE_AXIS_MISMATCH"):
            inspect_inputs(paths, records, selected=False)

    def test_nonpositive_scale(self):
        self.assert_rejected(
            "NONPOSITIVE_SCALER_RNA_SCALE",
            scaler={"rna_scale": np.zeros(2000, dtype=np.float32)},
        )

    def test_negative_inverse_target(self):
        rna = np.zeros((4, 2000), dtype=np.float32)
        rna[0, 0] = -1
        self.assert_rejected("NEGATIVE_TARGET_RNA", rna=rna)

    def test_atac_matrix_width(self):
        self.assert_rejected(
            "MATRIX_AXIS_MISMATCH_ATAC",
            atac=np.zeros((4, 1999), dtype=np.float32),
        )

    def test_nonfinite_encoder_value(self):
        rna = np.zeros((4, 2000), dtype=np.float32)
        rna[0, 0] = np.nan
        self.assert_rejected("NONFINITE_MATRIX_RNA", rna=rna)

    def test_invalid_zt(self):
        obs = pd.DataFrame(
            {
                "split": ["train", "train", "val", "val"],
                "ZT_num": [2, 6, 10, 99],
                "ct_label": [0, 0, 1, 1],
                "condition_id": [0] * 4,
            },
            index=[f"cell{i}" for i in range(4)],
        )
        self.assert_rejected("INVALID_ZT", obs=obs)

    def test_non_wt_condition(self):
        obs = pd.DataFrame(
            {
                "split": ["train", "train", "val", "val"],
                "ZT_num": [2, 6, 10, 14],
                "ct_label": [0, 0, 1, 1],
                "condition_id": [0, 0, 0, 1],
            },
            index=[f"cell{i}" for i in range(4)],
        )
        self.assert_rejected("NON_WT_CONDITION", obs=obs)

    def test_invalid_split(self):
        obs = pd.DataFrame(
            {
                "split": ["train", "train", "val", "test"],
                "ZT_num": [2, 6, 10, 14],
                "ct_label": [0, 0, 1, 1],
                "condition_id": [0] * 4,
            },
            index=[f"cell{i}" for i in range(4)],
        )
        self.assert_rejected("SPLIT_REPRESENTATION_MISMATCH", obs=obs)

    def test_obs_encoding_is_not_guessed(self):
        obs = pd.DataFrame(
            {
                "split": ["train", "train", "val", "val"],
                "ZT_num": ["2", "6", "10", "14"],
                "ct_label": [0, 0, 1, 1],
                "condition_id": [0] * 4,
            },
            index=[f"cell{i}" for i in range(4)],
        )
        self.assert_rejected("OBS_REPRESENTATION_UNSUPPORTED_ZT_NUM", obs=obs)

    def test_object_scaler_rejected(self):
        self.assert_rejected(
            "SCALER_READ_ERROR",
            scaler={"rna_mean": np.array(["unsafe"] * 2000, dtype=object)},
        )


if __name__ == "__main__":
    unittest.main()
