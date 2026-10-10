import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'efficiency')]
import benchmark_core as core
import evaluate_predictions as evaluation
import profile_command as profiler
import run_scalability as scale
import efficiency_summary as summary
from prepare_v31_cohort import build_cohort


class InputGuards(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.n = 48
        theta = np.linspace(0, core.TAU, self.n, endpoint=False)
        raw = np.ones((self.n, 3), dtype=np.float64)
        self.source = dict(x_rna=np.log1p(raw), x_rna_raw=raw, x_atac=np.log1p(raw),
            theta_true=theta, t_true_h=theta/core.TAU*24,
            cell_type_id=np.zeros(self.n, dtype=np.int16), condition_id=np.zeros(self.n, dtype=np.int16),
            sample_id=np.arange(self.n), sample_zt=np.repeat(np.arange(0, 24, 4), 8))
        self.genes, self.checkpoint = self.root/'genes.txt', self.root/'checkpoint.pt'
        self.genes.write_text('A\nB\nC\n', encoding='utf-8')
        self.checkpoint.write_bytes(b'fixture only')

    def build(self, name='cohort'):
        path = self.root/'source.npz'
        np.savez(path, **self.source)
        return build_cohort(path, self.genes, self.checkpoint, self.root/name, self.n, 3)

    def test_invalid_raw_count_rejected_before_output(self):
        for value in (np.inf, np.nan, -1., 2**31, 1.00001):
            self.source['x_rna_raw'][0,0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.build()
            self.assertFalse((self.root/'cohort').exists())

    def test_label_overflow_and_fraction_are_not_cast_silently(self):
        for value in (32768., 0.5, np.nan):
            self.source['cell_type_id'] = np.full(self.n, value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.build()

    def test_inconsistent_truth_units_rejected(self):
        self.source['t_true_h'][0] = 8
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            self.build()
        self.assertFalse((self.root/'cohort').exists())

    def test_truth_requires_unique_ids_and_known_zt(self):
        cohort = self.build()
        truth = core.load_truth(cohort/'evaluation_truth.npz')
        for key, value in (('row_id', np.repeat('duplicate', self.n)),
                           ('sample_zt', np.repeat(1, self.n))):
            path = self.root/'invalid.npz'
            np.savez(path, **{**truth, key:value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                core.load_truth(path)

    def test_unknown_fields_cannot_cross_method_boundary(self):
        cohort = self.build()
        data = core.load_method_input(cohort/'method_input.npz')
        for key in ('theta_true', 'hidden_truth'):
            path = self.root/'invalid.npz'
            np.savez(path, **data, **{key:np.zeros(self.n)})
            with self.subTest(key=key), self.assertRaises(ValueError):
                core.load_method_input(path)

    def test_invalid_bootstrap_count_leaves_no_output(self):
        cohort = self.build()
        truth = core.load_truth(cohort/'evaluation_truth.npz')
        prediction = self.root/'predictions.csv'
        core.write_predictions(prediction, truth['row_id'], truth['theta_true'])
        for count in (0, 1, -1, True, 2.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                evaluation.evaluate(cohort/'evaluation_truth.npz', prediction, 'fixture', self.root/'eval', count)
            self.assertFalse((self.root/'eval').exists())

    def test_registered_cohort_change_is_rejected(self):
        cohort = self.build()
        (cohort/'gene_names.txt').write_text('C\nB\nA\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'content changed'):
            scale.materialize_nested_scale_cohorts(cohort, self.root/'scale', sizes=(24,48))
        self.assertFalse((self.root/'scale').exists())

    def test_bad_nested_size_does_not_create_output(self):
        cohort = self.build()
        with self.assertRaises(ValueError):
            scale.materialize_nested_scale_cohorts(cohort, self.root/'scale', sizes=(6,48))
        self.assertFalse((self.root/'scale').exists())

    def test_prediction_hour_disagreement_is_rejected(self):
        path = self.root/'predictions.csv'
        path.write_text('row_id,pred_phase_rad,pred_h\na,0,12\nb,0,0\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            core.read_predictions(path, np.array(['a','b']))

    def test_undefined_correlation_is_json_null(self):
        metric = evaluation.metric_row(np.zeros(4), np.zeros(4))
        self.assertIsNone(metric['circular_correlation'])
        path = self.root/'metrics.json'
        core.write_json(path, metric)
        self.assertIn('null', path.read_text())
        self.assertNotIn('NaN', path.read_text())


class SummaryGuards(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input_path, self.truth_path = self.root/'input.bin', self.root/'truth.bin'
        self.input_path.write_bytes(b'input fixture')
        self.truth_path.write_bytes(b'truth fixture')
        for slug, label, _ in scale.DISPLAY_METHODS:
            run = self.root/'N00002'/slug
            evaluation_dir = run/'evaluation'
            resource = Path(str(run)+'.resource')
            evaluation_dir.mkdir(parents=True)
            resource.mkdir()
            prediction = run/'predictions.csv'
            prediction.write_text('row_id,pred_phase_rad\na,0\nb,1\n', encoding='utf-8')
            core.write_json(run/'method_manifest.json', dict(technical_status='PASS',
                inputs={'method_input':self.identity(self.input_path)},
                outputs={'predictions.csv':self.identity(prediction)}))
            primary = {name:0.5 for name in summary.PRIMARY_COLUMNS}
            core.write_json(evaluation_dir/'metrics.json', dict(method=label, primary={**primary, 'n_cells':2}))
            for name in ('source_data.csv', 'metrics_by_group.csv'):
                (evaluation_dir/name).write_text('fixture,value\na,1\n', encoding='utf-8')
            core.write_json(evaluation_dir/'evaluation_manifest.json', dict(technical_status='PASS',
                truth=self.identity(self.truth_path), prediction=self.identity(prediction),
                outputs={name:self.identity(evaluation_dir/name) for name in
                         ('metrics.json', 'source_data.csv', 'metrics_by_group.csv')}))
            core.write_json(resource/'resource_profile.json', dict(technical_status='PASS',
                wall_time_seconds=1., peak_process_tree_gpu_memory_mib=134,
                peak_process_tree_cpu_percent=0.))

    def identity(self, path):
        return dict(path=str(path), sha256=core.sha256_file(path))

    def test_methods_cannot_use_different_input_or_truth(self):
        other = self.root/'different.bin'
        other.write_bytes(b'different but validly registered')
        for name, key in [('method_manifest.json', 'inputs'), ('evaluation/evaluation_manifest.json', 'truth')]:
            path = self.root/'N00002'/'tempo'/name
            original = path.read_bytes()
            record = json.loads(original)
            if key == 'inputs':
                record[key]['method_input'] = self.identity(other)
            else:
                record[key] = self.identity(other)
            core.write_json(path, record)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'different input or truth'):
                summary.collect_completed_runs(self.root, (2,))
            path.write_bytes(original)

    def test_changed_metric_source_is_rejected(self):
        path = self.root/'N00002'/'tempo'/'evaluation'/'source_data.csv'
        path.write_text('changed,value\na,999\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'content changed'):
            summary.collect_completed_runs(self.root, (2,))

    def test_legacy_resource_values_are_preserved_but_not_plotted(self):
        records, _ = summary.collect_completed_runs(self.root, (2,))
        self.assertEqual(len(records), 4)
        for row in records:
            self.assertIsNone(row['peak_process_tree_gpu_memory_mib'])
            self.assertIsNone(row['peak_process_tree_cpu_percent'])
            self.assertEqual(row['legacy_gpu_memory_mib'], 134)
            self.assertEqual(row['legacy_cpu_percent'], 0.)
        self.assertEqual(json.loads((self.root/'N00002'/'tempo.resource'/'resource_profile.json').read_text())
                         ['peak_process_tree_gpu_memory_mib'], 134)

    def test_all_missing_resources_keep_method_legend(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        records, _ = summary.collect_completed_runs(self.root, (2,))
        figure, axis = plt.subplots()
        try:
            handles = summary._plot_resource(axis, records, (2,),
                {key:'#385581' for key in summary.METHOD_COLORS.values()},
                'peak_process_tree_gpu_memory_mib', 'GPU memory', 'Fixture')
            self.assertEqual([handle.get_label() for handle in handles],
                             [label for _, label, _ in scale.DISPLAY_METHODS])
            self.assertTrue(all(np.isnan(handle.get_ydata()).all() for handle in handles))
            self.assertTrue(any('NA' in text.get_text() for text in axis.texts))
        finally:
            plt.close(figure)


class ResourceGuards(unittest.TestCase):
    def query(self, text):
        return patch.object(profiler, '_query_gpu', return_value=argparse.Namespace(stdout=text))

    def test_device_memory_does_not_enter_process_peak(self):
        result = profiler._gpu_peaks([dict(process_tree_gpu_memory_mib=200,
            gpus=[dict(memory_used_mib=900, utilization_percent=60)])])
        self.assertEqual(result, (200,60))

    def test_unobserved_tree_is_not_a_root_only_measurement(self):
        with self.query('1, 200') as query:
            self.assertEqual(profiler._process_tree_gpu_sample({1}, tree_observed=False),
                             dict(memory_mib=None, status='UNAVAILABLE_PROCESS_TREE'))
            query.assert_not_called()

    def test_unavailable_and_unobserved_are_not_zero(self):
        for text, status in [('1, [N/A]', 'UNAVAILABLE_PROCESS_VALUE'), ('', 'NO_MATCHING_PROCESS_OBSERVED'),
                             ('2, 200', 'NO_MATCHING_PROCESS_OBSERVED')]:
            with self.subTest(text=text), self.query(text):
                self.assertEqual(profiler._process_tree_gpu_sample({1}), dict(memory_mib=None, status=status))

    def test_observed_zero_and_child_totals_are_retained(self):
        with self.query('1, 0'):
            self.assertEqual(profiler._process_tree_gpu_memory_mib({1}), 0)
        with self.query('1, 20\n2, 30\n3, 900'):
            self.assertEqual(profiler._process_tree_gpu_memory_mib({1,2}), 50)

    def test_one_unknown_matching_process_invalidates_total(self):
        with self.query('1, 20\n2, [N/A]'):
            self.assertIsNone(profiler._process_tree_gpu_memory_mib({1,2}))

    def test_query_timeout_is_bounded_and_missing(self):
        with patch.object(profiler.shutil, 'which', return_value='nvidia-smi'), \
                patch.object(profiler.subprocess, 'run', side_effect=subprocess.TimeoutExpired('nvidia-smi', 5)) as call:
            self.assertIsNone(profiler._query_gpu('--query-gpu=index'))
            self.assertEqual(call.call_args.kwargs['timeout'], 5)

    def test_nan_polling_interval_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as path, patch.object(profiler.subprocess, 'Popen') as start:
            with self.assertRaises(ValueError):
                profiler.profile(['python','-V'], Path(path)/'run', float('nan'))
            start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
