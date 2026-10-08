import contextlib
import importlib.util
import io
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

if sys.platform == 'win32':
    os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
import torch
import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'stage2'))
from stage2 import check_inputs
from stage2 import bootstrap_edges
from stage2 import export_edges
from stage2 import module_a
from stage2 import module_b
from stage2 import prepare_full_data_input
from stage2 import prepare_observation
from stage2 import prepare_observation_blockwise
from stage2 import prepare_metadata
from stage2 import run_stage2
from stage2.sde_model import top_k_per_target


class InputContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_negative_counts_cannot_cancel_in_library_sum(self):
        source = self.root / 'counts.npy'
        np.save(source, np.asarray([[2., -1.], [3., 4.]]))
        for prepare in (prepare_observation.prepare, prepare_observation_blockwise.prepare):
            with self.subTest(prepare=prepare.__module__), self.assertRaises(ValueError):
                prepare(source, self.root / 'output')
        self.assertFalse((self.root / 'output').exists())

    def test_observation_equivalence_and_no_overwrite(self):
        source = self.root / 'counts.npy'
        np.save(source, np.random.default_rng(11).poisson(4, size=(37, 9)))
        first, second = self.root / 'first', self.root / 'second'
        prepare_observation.prepare(source, first, seed=27)
        prepare_observation_blockwise.prepare(source, second, seed=27, row_chunk_size=3)
        for name in ('expr_final.npy', 'log_library_size.npy', 'keep_mask.npy'):
            np.testing.assert_array_equal(np.load(first / name), np.load(second / name))
        before = (first / 'expr_final.npy').read_bytes()
        with self.assertRaises(FileExistsError):
            prepare_observation.prepare(source, first, seed=28)
        self.assertEqual(before, (first / 'expr_final.npy').read_bytes())

    def test_nonfinite_jitter_and_empty_counts_are_rejected(self):
        source = self.root / 'counts.npy'
        np.save(source, np.ones((2, 3)))
        for prepare in (prepare_observation.prepare, prepare_observation_blockwise.prepare):
            with self.assertRaises(ValueError):
                prepare(source, self.root / 'output', jitter_sigma=float('nan'))
        np.save(source, np.empty((0, 3)))
        with self.assertRaises(ValueError):
            prepare_observation.prepare(source, self.root / 'output')

    def test_input_vector_shape_is_not_silently_flattened(self):
        source = self.root / 'phase.npy'
        np.save(source, np.ones((2, 2)))
        for align in (check_inputs._align, run_stage2._align):
            with self.subTest(align=align.__module__), self.assertRaises(ValueError):
                align(source, 4, None)

    def test_resume_input_mismatch_does_not_overwrite(self):
        source = self.root / 'expression.npy'
        np.save(source, np.ones((3, 4), dtype=np.float32))
        before = source.read_bytes()
        with self.assertRaises(ValueError):
            run_stage2._save_input(source, np.zeros((3, 4), dtype=np.float32))
        self.assertEqual(before, source.read_bytes())

    def test_technical_covariates_and_chunk_size_are_validated(self):
        for covariate in (np.ones((2, 2)), np.array([1., np.nan]), np.array([])):
            with self.assertRaises(ValueError):
                module_a.design_matrix(covariate)
        with self.assertRaises(ValueError):
            module_a.design_matrix(np.ones(4), ['a', 'b'])
        with self.assertRaises(ValueError):
            module_a.fit_technical(np.ones((4, 2)), np.ones((4, 1)), chunk_size=0)

    def test_technical_correction_retains_phase_signal_when_covariate_is_constant(self):
        y = np.column_stack((np.sin(np.arange(10)), np.cos(np.arange(10)))).astype(np.float32)
        design, _, _ = module_a.design_matrix(np.ones(10))
        _, effect, corrected = module_a.fit_technical(y, design, chunk_size=1)
        np.testing.assert_array_equal(effect, np.zeros_like(y))
        np.testing.assert_array_equal(corrected, y)

    def test_derived_input_cannot_mutate_existing_posterior_via_hardlink(self):
        source = self.root / 'source'
        source.mkdir()
        np.save(source / 'expr_final.npy', np.ones((3, 2), dtype=np.float32))
        np.save(source / 'phase.npy', np.arange(3, dtype=np.float32))
        np.save(source / 'phase_h.npy', np.full(3, 23., dtype=np.float32))
        np.save(source / 'gene_names.npy', np.asarray(['A', 'B']))
        np.save(source / 'phase_kappa.npy', np.full(3, 777., dtype=np.float32))
        np.save(source / 'knn_neighbor_idx.npy', np.zeros((3, 1), dtype=np.int64))
        (source / 'phase_posterior_manifest.json').write_text('original', encoding='utf-8')
        estimates = self.root / 'estimates.npz'
        np.savez(estimates, z_hat_source=np.arange(3), kappa_source=np.ones(3))
        neighbors = self.root / 'neighbors.npy'
        np.save(neighbors, np.arange(3).reshape(-1, 1))
        pooling = self.root / 'pooling.py'
        pooling.write_text('def uncertainty_weighted_pool_phase(p,k,n):\n    return p.copy(),k.copy()\n', encoding='utf-8')
        frozen = {p.name: p.read_bytes() for p in source.iterdir()}
        output = self.root / 'derived'
        prepare_full_data_input.prepare(source, estimates, neighbors, pooling, output)
        for name, data in frozen.items():
            self.assertEqual(data, (source / name).read_bytes(), name)
        self.assertFalse((source / 'phase_kappa.npy').samefile(output / 'phase_kappa.npy'))
        np.testing.assert_array_equal(np.load(output / 'phase_kappa.npy'), np.ones(3))
        self.assertFalse((output / 'phase_h.npy').exists())

    def test_stage2_top_k_rejects_sparse_misalignment(self):
        mask = sp.csr_matrix([[1, 0], [0, 1]])
        prior = sp.csr_matrix([[0, 2], [3, 0]])
        with self.assertRaises(ValueError):
            top_k_per_target(mask, prior, 1)

    def test_metadata_rejects_negative_counts_even_with_positive_row_sum(self):
        counts, mask, metadata = [self.root / name for name in ('counts.npy', 'mask.npy', 'metadata.csv')]
        np.save(counts, np.array([[2., -1.], [3., 4.]]))
        np.save(mask, np.ones(2, dtype=bool))
        metadata.write_text('cell_type,batch,group\nA,one,WT\nA,one,WT\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            prepare_metadata.prepare(counts, metadata, mask, self.root / 'output')
        self.assertFalse((self.root / 'output').exists())

    def test_bootstrap_passes_resampled_kappa_to_every_refit(self):
        source = self.root / 'input'
        source.mkdir()
        for name, value in {'expression': np.arange(8, dtype=np.float32).reshape(4, 2),
                            'phase': np.arange(4, dtype=np.float32),
                            'phase_kappa': np.arange(4, dtype=np.float32) + 10,
                            'genes': np.array(['G0', 'G1']), 'log_library_size': np.ones(4)}.items():
            np.save(source / (name + '.npy'), value)
        (source / 'unit_metadata.json').write_text('{"cell_type":"test","condition":"WT"}', encoding='utf-8')
        blocks = self.root / 'blocks.npy'
        np.save(blocks, np.array([0, 0, 1, 1]))
        ids = np.array(['fixture-a', 'fixture-b', 'fixture-c', 'fixture-d'])
        np.save(source / 'cell_ids.npy', ids)
        np.save(source / 'pool_members.npy', ids[:, None])
        skeleton = self.root / 'skeleton.npz'
        np.savez(skeleton, fixture=np.ones(1))
        primary_config = self.root / 'config.json'
        config = {key: inspect.signature(module_b.fit).parameters[key].default
                  for key in bootstrap_edges.FIT_FIELDS}
        config.update(group_lambda=3., min_phase_gap=.02, max_phase_gap=1.2,
                      ot_empty_source_policy='skip_record', target_total_epochs=1)
        primary_config.write_text(json.dumps(config), encoding='utf-8')
        calls = []

        def refit(phase, skeleton, ma, out, **kwargs):
            np.testing.assert_array_equal(np.load(kwargs['phase_kappa_path']), np.load(phase) + 10)
            calls.append(kwargs)
            for key in bootstrap_edges.FIT_FIELDS:
                self.assertEqual(kwargs[key], config[key], key)
            out.mkdir(parents=True)
            np.savez(out / 'sde_parameters.npz', edge_tf_indices=np.array([0]), edge_gene_indices=np.array([1]))

        fake_a, fake_b = Mock(), Mock()
        fake_a.__file__, fake_b.__file__ = module_a.__file__, module_b.__file__
        fake_b.fit.side_effect = refit
        scores = dict(dictys_coefficients=np.ones((1, 3)), dictys_rms=np.ones(1))
        arguments = ['bootstrap_edges.py', '--unit_input', str(source), '--skeleton', str(self.root / 'skeleton.npz'),
                     '--block_labels', str(blocks), '--block_cell_ids', str(source / 'cell_ids.npy'), '--output_dir', str(self.root / 'bootstrap'),
                     '--n_bootstrap', '2', '--epochs', '1', '--device', 'cpu', '--fit_config', str(primary_config)]
        with patch.object(sys, 'argv', arguments), patch.object(bootstrap_edges, 'build_reporter', return_value=Mock()), \
                patch.object(bootstrap_edges.importlib, 'import_module', side_effect=[fake_a, fake_b]), \
                patch.object(bootstrap_edges, 'score_from_parameter_archive', return_value=scores):
            bootstrap_edges.main()
        self.assertEqual(len(calls), 2)


class ModelRecovery(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        genes = np.asarray([f'G{i}' for i in range(6)])
        x = np.column_stack([np.sin(theta + i * .2) + .05 * np.cos(3 * theta + i) for i in range(6)]).astype(np.float32)
        self.ma = self.root / 'module_a'
        self.ma.mkdir()
        np.save(self.ma / 'technical_corrected_expression.npy', x)
        np.save(self.ma / 'gene_names.npy', genes)
        self.phase = self.root / 'phase.npy'
        self.kappa = self.root / 'kappa.npy'
        self.skeleton = self.root / 'skeleton.npz'
        np.save(self.phase, theta.astype(np.float32))
        np.save(self.kappa, np.full(96, 20, dtype=np.float32))
        mask = sp.csr_matrix(np.ones((2, 6), dtype=np.float32))
        prior = sp.csr_matrix(np.linspace(.1, 1.2, 12).reshape(2, 6))
        arrays = dict(tf_names=genes[:2], gene_names=genes)
        for key, matrix in [('tfgb', mask), ('A_kg_raw', prior)]:
            arrays.update({f'{key}_{name}': getattr(matrix, name) for name in ('data', 'indices', 'indptr')})
            arrays[f'{key}_shape'] = np.asarray(matrix.shape)
        np.savez(self.skeleton, **arrays)

    def fit(self, output, epochs, resume=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return module_b.fit(self.phase, self.skeleton, self.ma, output, phase_kappa_path=self.kappa,
                candidate_top_k=2, group_lambda=1., n_forward=2, pca_components=2,
                pca_max_features=6, ot_epsilon=.5, epochs=epochs, batch_size=32,
                gene_chunk_size=3, device='cpu', resume=resume)

    def test_interrupted_fit_matches_uninterrupted_parameters(self):
        full, resumed = self.root / 'full', self.root / 'resumed'
        self.fit(full, 2)
        self.fit(resumed, 1)
        self.fit(resumed, 2, resume=True)
        with np.load(full / 'sde_parameters.npz') as a, np.load(resumed / 'sde_parameters.npz') as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    def test_lower_epoch_resume_and_changed_input_are_rejected(self):
        output = self.root / 'fit'
        self.fit(output, 2)
        before = (output / 'config.json').read_bytes()
        with self.assertRaises(ValueError):
            self.fit(output, 1, resume=True)
        self.assertEqual(before, (output / 'config.json').read_bytes())
        np.save(self.kappa, np.full(96, 21, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            self.fit(output, 3, resume=True)

    def test_partial_output_is_not_silently_restarted(self):
        output = self.root / 'partial'
        output.mkdir()
        (output / 'training_log.jsonl').write_text('previous', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.fit(output, 1)
        self.assertEqual((output / 'training_log.jsonl').read_text(), 'previous')

    def test_export_rejects_different_gene_order(self):
        output = self.root / 'fit'
        self.fit(output, 1)
        with np.load(self.skeleton) as saved:
            arrays = {key: saved[key] for key in saved.files}
        arrays['gene_names'] = arrays['gene_names'][::-1]
        np.savez(self.skeleton, **arrays)
        metadata = self.root / 'unit_metadata.json'
        metadata.write_text('{"cell_type":"test","condition":"WT"}', encoding='utf-8')
        arguments = ['export_edges.py', '--parameters', str(output / 'sde_parameters.npz'),
                     '--skeleton', str(self.skeleton), '--unit_metadata', str(metadata),
                     '--output_dir', str(self.root / 'export')]
        with patch.object(sys, 'argv', arguments), patch.object(export_edges, 'build_reporter', return_value=Mock()), \
                self.assertRaisesRegex(ValueError, 'axes differ'):
            export_edges.main()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
