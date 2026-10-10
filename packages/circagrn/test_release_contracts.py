import argparse
import contextlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import Mock, patch

import test_review_contracts as fixtures
import numpy as np
import torch
from scipy.stats import spearmanr

bootstrap = fixtures.bootstrap_edges
trainer = fixtures.module_b


class ReleaseContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def primary_config(self):
        config = {key: inspect.signature(trainer.fit).parameters[key].default
                  for key in bootstrap.FIT_FIELDS}
        config['target_total_epochs'] = 2
        path = self.root / 'config.json'
        path.write_text(json.dumps(config), encoding='utf-8')
        return path, config

    def test_primary_fit_parameters_are_complete_and_overrides_rejected(self):
        path, config = self.primary_config()
        args = argparse.Namespace(epochs=2, **{key: None for key in bootstrap.FIT_FIELDS})
        actual = bootstrap.load_fit_config(path, args)
        self.assertEqual(actual, {key: config[key] for key in bootstrap.FIT_FIELDS})
        args.ot_empty_source_policy = 'skip_record'
        with self.assertRaisesRegex(ValueError, 'differs'):
            bootstrap.load_fit_config(path, args)

    def test_incomplete_primary_config_and_epoch_mismatch_are_rejected(self):
        path, config = self.primary_config()
        args = argparse.Namespace(epochs=3, **{key: None for key in bootstrap.FIT_FIELDS})
        with self.assertRaisesRegex(ValueError, 'epochs'):
            bootstrap.load_fit_config(path, args)
        config.pop('group_lambda')
        path.write_text(json.dumps(config), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            bootstrap.load_fit_config(path, args)

    def test_bootstrap_resume_identity_rejects_changed_input_before_rewrite(self):
        source = self.root / 'input.txt'
        source.write_text('a', encoding='utf-8')
        output = self.root / 'run'
        bootstrap.check_run_identity(output, [source], {'seed': 7}, False)
        before = (output / 'bootstrap_inputs.json').read_bytes()
        bootstrap.check_run_identity(output, [source], {'seed': 7}, True)
        source.write_text('b', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            bootstrap.check_run_identity(output, [source], {'seed': 7}, True)
        self.assertEqual((output / 'bootstrap_inputs.json').read_bytes(), before)

    def test_unregistered_bootstrap_directory_is_not_resumed(self):
        output = self.root / 'run'
        output.mkdir()
        (output / 'partial.txt').write_text('old', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'identity'):
            bootstrap.check_run_identity(output, [], {}, True)

    def test_zero_amplitude_has_no_defined_phase(self):
        coef = np.zeros((3, 2, 3))
        coef[:, 1, 1] = [0, 1, 1]
        amp, count, resultant, sd = bootstrap.phase_statistics(coef)
        np.testing.assert_array_equal(count, [0, 2])
        self.assertTrue(np.isnan(resultant[0]) and np.isnan(sd[0]))
        self.assertEqual(resultant[1], 1)
        self.assertEqual(sd[1], 0)

    def test_invalid_block_axes_and_missing_labels_fail(self):
        for labels in (np.ones((2, 2)), np.array([]), np.array(['a', '']), np.array([1., np.nan])):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                bootstrap.sample_blocks(labels, np.random.default_rng(1))

    def test_tied_score_spearman_matches_reference_and_constant_is_undefined(self):
        current = np.asarray([1., 1., 3., 4., 4.])
        previous = np.asarray([1., 2., 2., 4., 3.])
        model = Mock(beta0=torch.tensor(current), cos_h1=torch.zeros(5), sin_h1=torch.zeros(5))
        result, _ = trainer._ranking_diagnostics(model, previous, 1., 1.)
        self.assertAlmostEqual(result['score_spearman_previous'], spearmanr(current, previous).statistic)
        model.beta0 = torch.ones(5)
        result, _ = trainer._ranking_diagnostics(model, previous, 1., 1.)
        self.assertIsNone(result['score_spearman_previous'])

    def test_jacobian_diagnostics_and_requested_epoch_are_truthful(self):
        fixture = fixtures.ModelRecovery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        output = self.root / 'model'
        fixture.fit(output, 1)
        meta = json.loads((output / 'model_meta.json').read_text(encoding='utf-8'))
        with np.load(output / 'sde_parameters.npz') as z:
            amplitude = np.hypot(z['fourier_cos'], z['fourier_sin'])
            upper = np.bincount(z['edge_gene_indices'],
                weights=(np.abs(z['beta_e0']) + amplitude) / z['tf_scale'][z['edge_tf_indices']],
                minlength=len(z['gene_names'])) - z['degradation']
            self.assertAlmostEqual(meta['uniform_jacobian_row_bound'], float(upper.max()))
        self.assertLessEqual(meta['gershgorin_max_upper_bound'], meta['uniform_jacobian_row_bound'] + 1e-7)
        self.assertTrue(meta['checkpoint_policy'].startswith('epoch_1_'))

    def test_diagnostic_fixes_do_not_change_trained_parameters(self):
        previous = Path(__file__).parents[2] / 'batch2_snapshot/engine/stage2/module_b.py'
        if not previous.is_file():
            self.skipTest('Historical audit snapshot is not distributed with this package.')
        fixture = fixtures.ModelRecovery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        spec = importlib.util.spec_from_file_location('previous_trainer', previous)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        current_output, previous_output = self.root / 'new', self.root / 'old'
        fixture.fit(current_output, 1)
        with patch.object(fixtures.module_b, 'fit', old.fit):
            fixture.fit(previous_output, 1)
        with np.load(current_output / 'sde_parameters.npz') as a, np.load(previous_output / 'sde_parameters.npz') as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    def test_two_complete_cpu_bootstrap_refits(self):
        fixture = fixtures.ModelRecovery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        source = self.root / 'input'
        source.mkdir()
        arrays = {
            'expression': np.load(fixture.ma / 'technical_corrected_expression.npy'),
            'genes': np.load(fixture.ma / 'gene_names.npy'),
            'phase': np.load(fixture.phase), 'phase_kappa': np.load(fixture.kappa),
            'log_library_size': np.ones(96),
        }
        for name, value in arrays.items():
            np.save(source / (name + '.npy'), value)
        (source / 'unit_metadata.json').write_text('{"cell_type":"fixture","condition":"test"}', encoding='utf-8')
        blocks = self.root / 'blocks.npy'
        np.save(blocks, np.arange(96))
        ids = np.array([f'fixture-{i}' for i in range(96)])
        np.save(source / 'cell_ids.npy', ids)
        np.save(source / 'pool_members.npy', ids[:, None])
        path, config = self.primary_config()
        config.update(target_total_epochs=1, group_lambda=1., candidate_top_k=2,
            n_forward=2, pca_components=2, pca_max_features=6, ot_epsilon=.5,
            min_phase_gap=.02, max_phase_gap=1.2, ot_empty_source_policy='skip_record',
            batch_size=32, gene_chunk_size=3)
        path.write_text(json.dumps(config), encoding='utf-8')
        output = self.root / 'bootstrap'
        argv = ['bootstrap_edges.py', '--unit_input', str(source), '--skeleton', str(fixture.skeleton),
            '--block_labels', str(blocks), '--block_cell_ids', str(source / 'cell_ids.npy'), '--output_dir', str(output), '--fit_config', str(path),
            '--epochs', '1', '--n_bootstrap', '2', '--device', 'cpu']
        with patch.object(sys, 'argv', argv), patch.object(bootstrap, 'build_reporter', return_value=Mock()), contextlib.redirect_stdout(io.StringIO()):
            bootstrap.main()
        with np.load(output / 'edge_stability.npz') as result:
            self.assertTrue(np.all((result['selection_probability'] >= 0) & (result['selection_probability'] <= 1)))
            self.assertTrue(np.all(result['phase_defined_replicates'] <= 2))
        for index in range(2):
            saved = json.loads((output / f'replicate_{index:03d}/module_b/config.json').read_text(encoding='utf-8'))
            for key in bootstrap.FIT_FIELDS:
                self.assertEqual(saved[key], config[key])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
