from __future__ import annotations

import unittest

from chronoregnet_stage1.config import configure_phase_supervision, get_train_config


class PhaseSupervisionConfigTests(unittest.TestCase):
    def test_real_data_rejects_implicit_per_cell_sample_zt(self) -> None:
        cfg = get_train_config("mouse")
        with self.assertRaisesRegex(ValueError, "sample-level collection time"):
            configure_phase_supervision(cfg, data_mode="real")

    def test_group_only_real_data_contract(self) -> None:
        cfg = get_train_config("mouse")
        audit = configure_phase_supervision(
            cfg,
            data_mode="real",
            lambda_reg=0.0,
            lambda_anch=0.05,
            kappa_zt=0.8,
        )
        self.assertEqual(audit["mode"], "group_mean_only")
        self.assertAlmostEqual(
            audit["effective_group_anchor_strength"], 0.04)
        self.assertEqual(audit["warnings"], [])

    def test_inactive_group_anchor_is_reported(self) -> None:
        cfg = get_train_config("mouse", lambda_reg=0.0)
        audit = configure_phase_supervision(cfg, data_mode="real")
        self.assertEqual(audit["mode"], "label_free")
        self.assertIn("contributes exactly zero", audit["warnings"][0])

    def test_synthetic_defaults_remain_unchanged(self) -> None:
        cfg = get_train_config("mouse")
        audit = configure_phase_supervision(cfg, data_mode="synthetic")
        self.assertEqual(audit["mode"], "per_cell_direct")
        self.assertEqual(cfg.lambda_reg, 0.3)
        self.assertEqual(cfg.lambda_anch, 0.1)
        self.assertEqual(cfg.kappa_zt, 0.0)


if __name__ == "__main__":
    unittest.main()
