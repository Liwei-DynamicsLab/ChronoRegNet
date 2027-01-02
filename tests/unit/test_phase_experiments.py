import hashlib
import unittest

import numpy as np
import pandas as pd

from reproduce.experiments.modality_ablation.code import score_manuscript as modality
from reproduce.experiments.sample_zt_comparison import figure2gh as dispersion


class ModalityTests(unittest.TestCase):
    def setUp(self):
        self.table = pd.read_csv(modality.SOURCES / "calibrated_27.csv")

    def test_gene_order_and_split(self):
        inputs = modality.ROOT / "inputs"
        for name, digest in modality.PROTOCOL["registered_input_sha256"].items():
            self.assertEqual(hashlib.sha256((inputs / name).read_bytes()).hexdigest(), digest)
        genes = (modality.ROOT / modality.PROTOCOL["feature_order"]).read_text().splitlines()
        self.assertEqual(len(genes), len(set(genes)))
        self.assertEqual(len(genes), modality.PROTOCOL["seed_genes"] + modality.PROTOCOL["highly_variable_genes"])
        train = np.load(inputs / "train_idx.npy")
        validation = np.load(inputs / "val_idx.npy")
        np.testing.assert_array_equal(np.sort(np.r_[train, validation]), np.arange(20000))

    def test_calibrated_means_sample_sd_and_relative_reductions(self):
        modality.validate_table(self.table)
        summary = modality.summarize(self.table)
        self.assertEqual(summary.sample_sd_h.round(3).to_dict(), {
            "rna_only": 0.009, "rna_atac_concat": 0.639, "rna_atac_poe": 0.017,
        })
        means = summary.mean_h
        self.assertEqual(means.round(3).to_dict(), {
            "rna_only": 1.119, "rna_atac_concat": 1.047, "rna_atac_poe": 0.833,
        })
        reductions = 100 * (1 - means["rna_atac_poe"] / means)
        self.assertEqual(round(reductions["rna_only"], 1), 25.6)
        self.assertEqual(round(reductions["rna_atac_concat"], 1), 20.5)

    def test_reject_panel_mixup_duplicate_initialization_and_wrong_baseline(self):
        for field, value in (("feature_panel", "detected_79"), ("seed", 2026),
                             ("atac_encoder_omission_probability", 0.1)):
            changed = self.table.copy()
            changed.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                modality.validate_table(changed)

    def test_training_zt_alignment_handles_reflection_and_wraparound(self):
        zt = np.arange(0, 24, 4)
        phases = (0.3 - zt * np.pi / 12) % (2 * np.pi)
        calibration = modality.fit_calibration(phases, zt)
        self.assertEqual(calibration["sign"], -1)
        self.assertAlmostEqual(calibration["shift_rad"], 0.3)
        adjusted = modality.apply_calibration(np.array([0.3 + np.pi / 12]), calibration)
        self.assertAlmostEqual(modality.circular_error_h(adjusted, [0.0])[0], 1.0)


class DispersionTests(unittest.TestCase):
    def test_full_scan_and_exceptions_outside_displayed_points(self):
        scan = pd.read_csv(dispersion.SOURCES / "metrics.csv")
        errors = scan.pivot(index="kappa_bio", columns="arm", values="mae_h")
        self.assertEqual(list(errors.index), [i / 5 for i in range(1, 11)])
        self.assertTrue(errors[list(dispersion.SERIES)].notna().all().all())
        self.assertEqual(list(errors.index[errors.selected_78 >= errors.direct_sample_zt]), [0.2])
        contrast = errors.selected_78 - errors.zt_only
        self.assertEqual(list(contrast.index[contrast >= 0]), [1.2, 1.4])
        self.assertEqual(contrast.idxmin(), 1.6)

    def test_four_point_selection_and_reference(self):
        rows = dispersion.manuscript_table()
        self.assertEqual(set(rows.kappa_bio), {0.2, 0.8, 1.6, 2.0})
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows.initialization_seed.isna().sum(), 4)
        self.assertTrue(rows[rows.arm == "direct_sample_zt"].initialization_seed.isna().all())
        point = rows[rows.kappa_bio == 1.6].set_index("arm")
        self.assertEqual(point.mae_h.round(3).to_dict(), {
            "selected_78": 1.314, "zt_only": 2.086, "direct_sample_zt": 2.977,
        })
        self.assertAlmostEqual(point.loc["selected_78", "delta_mae_h"], -0.7721869908915964)
        self.assertTrue((rows[rows.arm == "zt_only"].delta_mae_h == 0).all())

    def test_reject_missing_or_duplicate_arms_and_inverted_deltas(self):
        scan = pd.read_csv(dispersion.SOURCES / "metrics.csv")
        self.assertEqual(len(scan), 40)
        reference = scan[(scan.key == "kappa_16") & (scan.arm == "zt_only")]
        wrong_sign = scan.assign(delta_vs_clockvae_zt_h=-scan.delta_vs_clockvae_zt_h)
        for changed in (scan.drop(reference.index), pd.concat([scan, reference]), wrong_sign):
            with self.assertRaises(ValueError):
                dispersion.select_panels(changed)
