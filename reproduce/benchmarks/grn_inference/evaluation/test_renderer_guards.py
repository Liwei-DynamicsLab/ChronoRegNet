import csv
import tempfile
import unittest
from pathlib import Path

import render_threshold_checkpoint as renderer
import evaluate_threshold_metrics as metrics


class SourceGuards(unittest.TestCase):
    def test_threshold_labels_cannot_be_truncated(self):
        for label in (0.2, -0.2, 1.2):
            with self.subTest(label=label), self.assertRaises(metrics.ThresholdMetricError):
                metrics._curve_and_summary([1, label], [1, 0])

    def test_nonfinite_and_out_of_range_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'curve.csv'
            for value in ('nan', 'inf', '-0.1', '1.1'):
                with self.subTest(value=value):
                    path.write_text(f'precision,recall,prevalence,ZT\n{value},0.1,0.01,\n')
                    with self.assertRaises(renderer.RenderError):
                        renderer._read_rows(path)

    def test_mixed_universe_prevalence_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'curve.csv'
            path.write_text('precision,recall,prevalence,ZT\n0.2,0.1,0.01,\n0.1,0.3,0.02,\n')
            with self.assertRaises(renderer.RenderError):
                renderer._read_rows(path)

    def test_valid_numeric_rows_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'curve.csv'
            path.write_text('precision,recall,prevalence,ZT\n0.2,0.1,0.01,\n')
            self.assertEqual(renderer._read_rows(path)[0]['precision'], '0.2')


if __name__ == '__main__':
    unittest.main()
