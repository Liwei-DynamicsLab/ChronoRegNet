import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


_spec = importlib.util.spec_from_file_location("zt_evaluation", Path(__file__).with_name("evaluate_zt.py"))
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.zt = np.array([0, 4, 8, 12, 16, 20, 0, 8, 16], dtype=float)
        self.theta = self.zt * np.pi / 12

    def assertCircularEqual(self, first, second, tolerance=1e-12):
        residual = np.angle(np.exp(1j * (np.asarray(first) - np.asarray(second))))
        self.assertLess(float(np.max(np.abs(residual))), tolerance)

    def test_recovers_global_rotation_without_truth(self):
        phase = np.mod(self.theta + 1.3, 2 * np.pi)
        fit = evaluation.fit_calibration(phase, self.zt)
        self.assertEqual(fit["sign"], 1)
        self.assertCircularEqual(evaluation.apply_calibration(phase, fit), self.theta)
        self.assertAlmostEqual(fit["r_plus"], 1)

    def test_recovers_reversed_direction(self):
        phase = np.mod(0.7 - self.theta, 2 * np.pi)
        fit = evaluation.fit_calibration(phase, self.zt)
        self.assertEqual(fit["sign"], -1)
        self.assertCircularEqual(evaluation.apply_calibration(phase, fit), self.theta)

    def test_fixed_reference_rotation_is_absorbed_not_applied_twice(self):
        native_phase = np.mod(self.theta * -1 + 0.4, 2 * np.pi)
        origin_shift = 2.8
        official_phase = np.mod(native_phase + origin_shift, 2 * np.pi)
        from_native = evaluation.fit_calibration(native_phase, self.zt)
        from_official = evaluation.fit_calibration(official_phase, self.zt)
        self.assertCircularEqual(evaluation.apply_calibration(native_phase, from_native),
                                 evaluation.apply_calibration(official_phase, from_official))
        net_shift = from_official["shift_rad"] + from_official["sign"] * origin_shift
        self.assertCircularEqual(net_shift, from_native["shift_rad"])

    def test_validation_labels_cannot_change_fitted_transform(self):
        train_phase = self.theta + 0.3
        fit = evaluation.fit_calibration(train_phase, self.zt)
        validation_phase = np.array([0.2, 1.0, 5.8])
        before = evaluation.apply_calibration(validation_phase, fit)
        validation_zt = np.array([0, 4, 8])
        validation_truth = np.array([2.0, 3.0, 4.0])
        validation_zt[:] = 20
        validation_truth[:] = 0
        after = evaluation.apply_calibration(validation_phase, fit)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(set(evaluation.fit_calibration.__code__.co_varnames[:2]),
                         {"training_phase_rad", "training_sample_zt_h"})

    def test_constant_prediction_stays_constant(self):
        phase = np.repeat(0.91, len(self.zt))
        fit = evaluation.fit_calibration(phase, self.zt)
        self.assertEqual(fit["sign"], 1)
        self.assertTrue(fit["direction_tied"])
        self.assertTrue(fit["constant_training_phase"])
        calibrated = evaluation.apply_calibration(phase, fit)
        np.testing.assert_array_equal(calibrated, np.repeat(calibrated[0], len(phase)))

    def test_zero_resultant_is_recorded_without_rejection(self):
        phase = np.zeros(6)
        fit = evaluation.fit_calibration(phase, np.arange(0, 24, 4))
        self.assertEqual(fit["sign"], 1)
        self.assertEqual(fit["shift_rad"], 0)
        self.assertTrue(fit["offset_unidentified"])
        self.assertTrue(fit["degenerate"])

    def test_circular_error_wrap_and_antipode(self):
        observed = evaluation.circular_error_h(np.array([23, 0, 6]) * np.pi / 12,
                                              np.array([1, 12, 6]) * np.pi / 12)
        np.testing.assert_allclose(observed, [2, 12, 0], atol=1e-12)

    def test_rejects_invalid_training_vectors(self):
        for phase, zt in (([], []), ([0, 1], [0]), ([np.nan], [0]), ([0], [24])):
            with self.assertRaises(ValueError):
                evaluation.fit_calibration(phase, zt)

    def test_source_mutation_is_detected_by_fresh_hash(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "prediction.csv"
            path.write_text("phase\n0.1\n", encoding="utf-8")
            evidence = evaluation.native.Evidence()
            record = evidence.record(path)
            evaluation.recheck([record], evidence, "Unchanged source")
            path.write_text("phase\n0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluation.recheck([record], evidence, "Changed source")


if __name__ == "__main__":
    unittest.main()
