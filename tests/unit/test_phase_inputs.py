"""Regression tests for RNA axis identity and the separate S7 point-phase protocol."""

import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy.io as sio

from chronoregnet import pooling
from chronoregnet._execution.execution import file_record
from chronoregnet.circagrn import input_identity, prepare_full_data_input, prepare_metadata
from chronoregnet.circagrn import module_b, prepare_observation, prepare_observation_blockwise
from chronoregnet.circagrn.sde_model import optimal_transport_pairs, phase_moments


S7 = Path(__file__).resolve().parents[2] / "reproduce/experiments/phase_input_ablation"


def script(name):
    spec = importlib.util.spec_from_file_location(f"s7_{name}", S7 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SquareAxisTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.paths = [self.root / name for name in ("rna.mtx", "cells.txt", "genes.txt", "metadata.csv")]
        self.rna = np.array([[1, 2, 0], [0, 4, 0], [7, 0, 2]])
        sio.mmwrite(self.paths[0], self.rna)
        self.ids = np.array(["001", "002", "003"])
        self.paths[1].write_text("001\n002\n003\n", encoding="utf-8")
        self.paths[2].write_text("a\nb\nc\n", encoding="utf-8")
        self.meta = pd.DataFrame({"cell_id": self.ids, "cell_type": "CT", "condition": "control", "batch": "B",
                                  "rna_target_umi": [3, 4, 9]})
        self.meta.to_csv(self.paths[3], index=False)

    def load(self, orientation="cells_by_genes", key="rna_target_umi"):
        return pooling.load_rna(*self.paths, orientation=orientation, umi_key=key)[0].toarray()

    def test_explicit_axes(self):
        np.testing.assert_array_equal(self.load(), self.rna)
        sio.mmwrite(self.paths[0], self.rna.T)
        np.testing.assert_array_equal(self.load("genes_by_cells"), self.rna)
        for orientation, column in ((None, "rna_target_umi"), ("genes_by_cells", None),
                                    ("genes_by_cells", "missing"), ("cells_by_genes", "rna_target_umi")):
            with self.subTest(orientation=orientation, column=column), self.assertRaises(ValueError):
                self.load(orientation, column)

    def test_rectangular_auto_detection(self):
        self.paths[2].write_text("a\nb\n", encoding="utf-8")
        for matrix in (self.rna[:, :2], self.rna[:, :2].T):
            sio.mmwrite(self.paths[0], matrix)
            np.testing.assert_array_equal(self.load(None, None), self.rna[:, :2])

    def test_independent_totals_and_ids(self):
        for column, wrong in (("rna_target_umi", [4, 3, 9]), ("cell_id", self.ids[::-1]),
                              ("barcode", self.ids[::-1])):
            self.meta.assign(**{column: wrong}).to_csv(self.paths[3], index=False)
            with self.subTest(column=column), self.assertRaises(ValueError):
                self.load()

    def pool(self):
        np.save(self.root / "cell_ids.npy", self.ids)
        np.save(self.root / "stage1_phases.npy", np.arange(3))
        np.save(self.root / "stage1_kappa.npy", np.ones(3))
        output = self.root / "pool"
        args = ["--stage1_dir", self.root, "--output_dir", output, "--k", 1,
                "--rna_mtx", self.paths[0], "--rna_barcodes", self.paths[1],
                "--rna_genes", self.paths[2], "--cell_meta", self.paths[3],
                "--rna_orientation", "cells_by_genes", "--rna_umi_key", "rna_target_umi"]
        pooling.main(list(map(str, args)))
        return output

    def test_metadata_matches_pool_and_observation(self):
        output = self.pool()
        counts = output / "rna_counts_pooled.npy"
        observed = self.root / "observed"
        prepare_observation_blockwise.prepare(counts, observed, low_pct=0, high_pct=100)
        mask = observed / "keep_mask.npy"
        metadata = output / "cell_metadata.csv"
        destination = self.root / "metadata"
        prepare_metadata.main(list(map(str, ["--pooled_counts", counts, "--metadata_csv", metadata,
                                             "--keep_mask", mask, "--out_dir", destination,
                                             "--condition_col", "condition"])))
        np.testing.assert_array_equal(np.load(destination / "log_library_size.npy"),
                                      np.load(observed / "log_library_size.npy"))
        target = self.root / "invalid"
        manifest = observed / "observation_manifest.json"
        record = json.loads(manifest.read_text(encoding="utf-8"))
        for section, message in [(record["input"], "observation input"),
                                 (record["outputs"]["keep_mask"], "observation output")]:
            original = section["sha256"]
            section["sha256"] = "0" * 64
            manifest.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                prepare_metadata.prepare(counts, metadata, mask, target, condition_col="condition")
            section["sha256"] = original
        manifest.rename(observed / "unavailable.json")
        with self.assertRaisesRegex(ValueError, "observation_manifest"):
            prepare_metadata.prepare(counts, metadata, mask, target, condition_col="condition")
        self.assertFalse(target.exists())

    def test_existing_transfer_cannot_reauthorize_transposed_rna(self):
        x = self.root / "expr_final.npy"
        depth = self.root / "log_library_size.npy"
        ids = self.root / "cell_ids.npy"
        neighbors = self.root / "knn_neighbor_idx.npy"
        np.save(x, self.rna)
        np.save(depth, np.log1p(self.rna.sum(axis=1)))
        np.save(ids, self.ids)
        np.save(neighbors, np.array([[1], [2], [0]]))
        np.save(self.root / "phase.npy", np.arange(3))
        np.save(self.root / "gene_names.npy", np.array(["a", "b", "c"]))
        transfer = self.root / "transfer_manifest.json"
        files = {p.name: file_record(p) for p in self.root.glob("*.npy")}
        transfer.write_text(json.dumps({"status": "PASS", "files": files}), encoding="utf-8")
        args = argparse.Namespace(transfer_manifest=transfer, rna_expression=x, cell_ids=ids,
                                  log_library_size=depth)
        input_identity.verify_handoff(args, 3, None)
        output = self.root / "invalid"
        for path in (x, depth):
            bad = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(input_identity, "_TRANSPOSED_RNA", {bad}):
                with self.assertRaisesRegex(ValueError, "transposed"):
                    input_identity.verify_handoff(args, 3, None)
                with self.assertRaisesRegex(ValueError, "transposed"):
                    prepare_full_data_input.prepare(self.root, x, neighbors, Path(__file__), output)
            self.assertFalse(output.exists())

    def test_pool_to_observation_rejects_legacy_or_modified_cache(self):
        output = self.pool()
        counts = output / "rna_counts_pooled.npy"
        manifest = output / "pooling_manifest.json"
        original = manifest.read_bytes()
        manifest.rename(output / "other.json")
        for module in (prepare_observation, prepare_observation_blockwise):
            with self.assertRaisesRegex(ValueError, "pooling_manifest"):
                module.prepare(counts, output / "unregistered")
        manifest.write_bytes(original)
        self.assertTrue(json.loads(original)["raw_and_pooled_umi_verified"])
        neighbors = np.load(output / "knn_neighbor_idx_sum.npy")
        np.testing.assert_array_equal(np.load(counts), self.rna + self.rna[neighbors].sum(axis=1))
        for i, module in enumerate((prepare_observation, prepare_observation_blockwise)):
            module.prepare(counts, output / str(i), low_pct=0, high_pct=100)
        manifest.write_text('{"cell_axis_verified": true, "schema_version": "1.0"}', encoding="utf-8")
        for module in (prepare_observation, prepare_observation_blockwise):
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                module.prepare(counts, output / "legacy")
        manifest.write_bytes(original)
        np.save(counts, self.rna)
        for module in (prepare_observation, prepare_observation_blockwise):
            with self.assertRaisesRegex(ValueError, "checksum"):
                module.prepare(counts, output / "changed")


class PhaseAblationTests(unittest.TestCase):
    def test_default_is_still_uncertainty_aware(self):
        params = inspect.signature(module_b.fit).parameters
        self.assertEqual(params["phase_representation"].default, "latent")
        self.assertIsNone(params["source_mask_path"].default)
        theta = np.array([0., np.pi / 2])
        np.testing.assert_array_equal(phase_moments(theta, [0, 0]), np.zeros((2, 2)))
        np.testing.assert_allclose(phase_moments(theta, [0, 1], "point"), np.eye(2), atol=1e-7)
        with self.assertRaises(ValueError):
            phase_moments(theta, [0, 1], "unknown")

    def test_source_restriction_preserves_destination_axis(self):
        theta = np.repeat(np.arange(4) * np.pi / 2, 2)
        features = np.ones((8, 1))
        params = dict(min_gap=1.4, max_gap=1.7, n_anchors=4)
        source = np.arange(8) != 0
        starts, ends, *_ = optimal_transport_pairs(theta, features, source_mask=source, **params)
        np.testing.assert_array_equal(np.unique(starts), np.flatnonzero(source))
        self.assertIn(0, ends)
        for bad in (np.ones(8), np.zeros(8, bool), np.ones(7, bool)):
            with self.assertRaisesRegex(ValueError, "source_mask"):
                optimal_transport_pairs(theta, features, source_mask=bad, **params)

    def test_intersection_and_frozen_cache(self):
        prep = script("prepare")
        theta = np.arange(24) * np.pi / 12
        modified = theta.copy()
        modified[1:3] = 0
        mask = prep.common_source_mask(dict(clockvae=theta, direct_zt=theta, true_phase=modified))
        self.assertFalse(mask[0])
        self.assertTrue(mask[4])
        with self.assertRaisesRegex(ValueError, "stale"):
            prep.verify(S7 / "source_data.csv", prep.HASHES["corrected_module_a"]["CT1"])

    def test_figure_grid_and_missingness(self):
        prep = script("prepare")
        with patch.dict(sys.modules, {"prepare": prep}):
            plot = script("plot")
        source = S7 / "source_data.csv"
        prep.verify(source, prep.HASHES["figure_sources"]["source_data.csv"])
        table = pd.read_csv(source, float_precision="round_trip")
        expected = plot.values(table)
        self.assertEqual(expected.shape, (6, 2, 3, 3))
        np.testing.assert_array_equal(plot.values(table.iloc[::-1]), expected)
        with self.assertRaises(ValueError):
            plot.values(table.iloc[1:])
        table.loc[0, "CT3"] = np.nan
        with self.assertRaises(ValueError):
            plot.values(table)

    def test_phase_input_contrasts(self):
        prep = script("prepare")
        with patch.dict(sys.modules, {"prepare": prep}):
            plot = script("plot")
        self.assertEqual(plot.SPEC["id"], "S7")
        self.assertEqual(plot.ARMS, ("Direct ZT", "ClockVAE", "True phase"))
        self.assertEqual(plot.SPEC["scopes"], ["Global", "ZT-resolved"])
        bars = plot.values(pd.read_csv(S7 / "source_data.csv", float_precision="round_trip"))
        direct, inferred, true = np.moveaxis(bars, -1, 0)
        self.assertTrue((inferred[:3] > direct[:3]).all())
        self.assertTrue((true[3:] < inferred[3:]).all())
        self.assertTrue((inferred[3:] < direct[3:]).all())
        reduction = 100 * (1 - inferred[3] / direct[3])
        np.testing.assert_array_equal(reduction.round(1), [[57.8, 41.4, 23.5], [12.5, 26.7, 15.1]])

    def test_phase_table_verifier_detects_swapped_ct_values(self):
        prep = script("prepare")
        with patch.dict(sys.modules, {"prepare": prep}):
            plot = script("plot")
            with patch.dict(sys.modules, {"plot": plot}):
                verifier = script("verify_summaries")
        data = pd.read_csv(S7 / "source_data.csv", float_precision="round_trip")
        keys = ["arm", "registered_scope", "sparsity"]
        raw = data.rename(columns={"scope": "registered_scope", "density": "sparsity"})
        raw["arm"] = raw.arm.str.lower().str.replace(" ", "_")
        with tempfile.TemporaryDirectory() as tmp, patch.object(verifier, "verify"):
            raw.pivot(index=keys, columns="metric", values="macro").to_csv(
                Path(tmp) / "phase_macro_fixed_density.csv")
            rows = raw.melt(id_vars=keys + ["metric"], value_vars=prep.PROTOCOL["ct_order"],
                            var_name="cell_type")
            rows.pivot(index=keys + ["cell_type"], columns="metric", values="value").to_csv(
                Path(tmp) / "phase_fixed_density.csv")
            verifier.check_tables(Path(tmp), data)
            with self.assertRaisesRegex(ValueError, "differs from phase_fixed_density.csv"):
                verifier.check_tables(Path(tmp), data.rename(columns={"CT1": "CT2", "CT2": "CT1"}))

    def test_fit_adapter_only_uses_verified_point_inputs(self):
        prep = script("prepare")
        with patch.dict(sys.modules, {"prepare": prep}):
            adapter = script("fit")
        with tempfile.TemporaryDirectory() as tmp, patch.object(adapter, "fit") as fit:
            root = Path(tmp)
            args = (root / "prepared", root / "skeleton.npz", root / "fits", "CT4", "direct_zt")
            args[1].write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "stale"):
                adapter.run(*args)
            fit.assert_not_called()
            with patch.object(adapter, "verify"), patch.object(adapter, "verify_unit") as check:
                adapter.run(*args)
                check.assert_called_once_with(root / "prepared/CT4", "CT4")
            self.assertEqual(fit.call_args.args[0], root / "prepared/CT4/direct_zt_phase.npy")
            options = fit.call_args.kwargs
            self.assertEqual(options["source_mask_path"], root / "prepared/CT4/source_mask.npy")
            self.assertEqual(options["phase_representation"], "point")
            self.assertEqual((options["epochs"], options["seed"]), (500, 2029))
            self.assertFalse(options["resume"])
            inspect.signature(module_b.fit).bind(*fit.call_args.args, **options)
