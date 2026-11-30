import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from circagrn_benchmark import io, scheme2


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Scheme2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.universe = self.root / 'universe.csv'
        write_csv(self.universe, [
            dict(cell_type='CT1', scenario='fixture', seed='42', source=tf, target='G',
                 is_true_edge=truth, is_candidate=True, is_primary_evaluation_universe=True,
                 beta0_gt=weight, beta_cos_gt=0, beta_sin_gt=0)
            for tf, truth, weight in [('A', True, 3), ('B', True, 1), ('C', False, 0), ('D', False, 0)]
        ])

    def tearDown(self):
        self.temp.cleanup()

    def evaluate(self, rows, **options):
        prediction = self.root / 'pred.csv'
        write_csv(prediction, rows)
        return scheme2.evaluate_scheme2(
            universe_path=self.universe, prediction_path=prediction, output_dir=self.root / 'result',
            method_id='fixture', method_kind=options.pop('method_kind', 'static_signed'), cell_type='CT1',
            scenario='fixture', seed='42', sparsity=options.pop('sparsity', 0.5), **options)

    def test_conditional_target_l1_and_sign(self):
        value = self.evaluate([dict(source=tf, target='G', score=2, weight=weight)
                               for tf, weight in [('A', -2), ('B', 2)]])
        self.assertEqual(value['intersection']['prediction_precision'], 1)
        self.assertEqual(value['intersection']['gt_recall'], 1)
        self.assertEqual(value['weight_accuracy']['mean_edge_mae'], 0.25)
        self.assertEqual(value['weight_accuracy']['signed_supplement']['mean_edge_mae'], 0.75)

    def test_zero_scores_do_not_fill_top_k(self):
        value = self.evaluate([dict(source=tf, target='G', score=0, weight=0) for tf in 'ABCD'])
        self.assertEqual(value['selection']['n_selected_edges'], 0)
        self.assertIsNone(value['weight_accuracy']['mean_edge_mae'])
        self.assertEqual(value['scientific_status'], 'NOT_EVALUABLE_NO_INTERSECTION')

    def test_lexical_tie_breaking_does_not_read_gt(self):
        value = self.evaluate([dict(source=tf, target='G', score=1, weight=1) for tf in 'DCBA'], sparsity=0.25)
        with (self.root / 'result/selected_edges.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([r['source'] for r in rows], ['A'])
        self.assertEqual(value['selection']['n_requested_edges'], 1)

    def test_duplicate_prediction_rejected(self):
        with self.assertRaises(scheme2.Scheme2Error):
            self.evaluate([dict(source='A', target='G', score=1, weight=1)] * 2)

    def test_wrong_ct_rejected(self):
        with self.assertRaises(scheme2.Scheme2Error):
            scheme2._read_universe(self.universe, cell_type='CT2', scenario='fixture', seed='42')

    def test_missing_scope_labels_rejected(self):
        for module, function, error in ((scheme2, '_filtered_row', scheme2.Scheme2Error), (io, '_matches', io.ContractError)):
            for missing in ('cell_type', 'scenario', 'seed'):
                row = dict(cell_type='CT1', scenario='fixture', seed='42')
                del row[missing]
                with self.subTest(module=module.__name__, missing=missing), self.assertRaises(error):
                    getattr(module, function)(row, cell_type='CT1', scenario='fixture', seed='42')

    def test_snapshot_selection_changes_by_zt(self):
        rows = []
        for tf, weights in [('A', [4, 0, 0, 0, 0, 0]), ('B', [0, 4, 4, 4, 4, 4])]:
            rows.append(dict(source=tf, target='G', score=4, **{f'ZT{h}': w for h, w in zip(scheme2.ZT_HOURS, weights)}))
        value = self.evaluate(rows, method_kind='six_zt_signed', sparsity=0.25, selection_policy='per_zt')
        self.assertEqual(value['selection']['n_unique_selected_edges'], 2)
        self.assertEqual(value['selection']['n_selected_edge_timepoints'], 6)
        self.assertEqual(value['intersection']['macro_gt_recall'], 0.5)

    def test_continuous_rms_matches_six_equal_time_samples(self):
        prediction = scheme2.Scheme2Prediction('A', 'G', 1, 'continuous_fourier', beta0=2, beta_cos=3, beta_sin=4)
        expected = math.sqrt(sum(prediction.weight(h) ** 2 for h in scheme2.ZT_HOURS) / 6)
        self.assertAlmostEqual(prediction.selection_magnitude(), expected)


if __name__ == '__main__':
    unittest.main()
