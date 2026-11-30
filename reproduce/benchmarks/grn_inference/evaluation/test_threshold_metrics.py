from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("evaluate_threshold_metrics.py")
SPEC = importlib.util.spec_from_file_location("evaluate_threshold_metrics", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Scheme2V3ThresholdMetricTest(unittest.TestCase):
    def test_f0_1_uses_standard_f_beta_formula(self) -> None:
        observed = MODULE._f_beta(precision=0.5, recall=0.25)
        expected = (1.0 + 0.01) * 0.5 * 0.25 / (0.01 * 0.5 + 0.25)
        self.assertAlmostEqual(observed, expected)

    def test_ties_enter_curve_as_one_cutoff(self) -> None:
        curve, summary = MODULE._curve_and_summary(
            labels=[1, 0, 1, 0],
            scores=[2.0, 2.0, 1.0, 0.0],
        )
        self.assertEqual(len(curve), 3)
        self.assertEqual(curve[0]["n_selected_with_ties"], 2)
        self.assertEqual(curve[0]["true_positive"], 1)
        self.assertEqual(summary["n_distinct_score_cutoffs"], 3)

    def test_partial_aupr_is_truncated_at_recall_0p3(self) -> None:
        labels = [1, 0, 0, 1, 1, 1]
        scores = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
        _, summary = MODULE._curve_and_summary(labels, scores)
        expected = 0.25 * 1.0 + 0.05 * 0.5
        self.assertAlmostEqual(summary["partial_aupr_recall_0_0p3"], expected)
        self.assertAlmostEqual(
            summary["partial_aupr_recall_0_0p3_normalized"], expected / 0.3
        )

    def test_average_precision_matches_step_area(self) -> None:
        _, summary = MODULE._curve_and_summary(
            labels=[1, 0, 1, 0],
            scores=[4.0, 3.0, 2.0, 1.0],
        )
        self.assertAlmostEqual(
            summary["average_precision_selection_score"],
            0.5 * 1.0 + 0.5 * (2.0 / 3.0),
        )

    def test_empty_or_nonfinite_inputs_fail(self) -> None:
        with self.assertRaises(MODULE.ThresholdMetricError):
            MODULE._curve_and_summary([], [])
        with self.assertRaises(MODULE.ThresholdMetricError):
            MODULE._curve_and_summary([1], [math.nan])

    def test_csv_writer_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            MODULE._write_csv(path, [{"x": 1}])
            with self.assertRaises(FileExistsError):
                MODULE._write_csv(path, [{"x": 2}])


if __name__ == "__main__":
    unittest.main()
