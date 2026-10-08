"""Adapter contracts at third-party output and final-fit boundaries."""
import importlib.util
import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(method, filename):
    spec = importlib.util.spec_from_file_location('review_' + method, ROOT / 'methods' / method / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tempo = load('tempo', 'run_tempo.py')
cyclum = load('cyclum', 'run_cyclum.py')
clockvae = load('clockvae', 'run_clockvae.py')


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def posterior(self, values, barcodes=('a', 'b'), branch='0'):
        suffix = 'cell_posterior.tsv' if branch == 'opt' else branch + '/cell_phase_estimation/cell_posterior.tsv'
        path = self.root / 'tempo_results' / ('opt/' + suffix if branch == 'opt' else suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(values, columns=['bin_' + str(i) for i in range(len(values[0]))])
        frame.insert(0, 'barcode', barcodes)
        frame.to_csv(path, sep='\t', index=False)
        return path

    def test_grid_starts_at_zero_and_preserves_row_order(self):
        self.posterior([[1, 0, 0, 0], [0, 1, 0, 0]])
        np.testing.assert_allclose(tempo._read_phase(self.root, np.array(['b', 'a'])), [np.pi / 2, 0], atol=1e-12)

    def test_null_shuffle_is_never_selected(self):
        path = self.root / 'evidence/shuffle_9/cell_phase_estimation/cell_posterior.tsv'
        path.parent.mkdir(parents=True)
        path.write_text('barcode\tbin_0\na\t1\n')
        with self.assertRaises(ValueError):
            tempo._read_phase(self.root, np.array(['a']))

    def test_optimal_posterior_has_priority(self):
        self.posterior([[1, 0, 0, 0]], ('a',))
        self.posterior([[0, 1, 0, 0]], ('a',), 'opt')
        np.testing.assert_allclose(tempo._read_phase(self.root, np.array(['a'])), [np.pi / 2])

    def test_multiple_steps_without_optimal_result_are_rejected(self):
        self.posterior([[1, 0, 0, 0]], ('a',), '0')
        self.posterior([[0, 1, 0, 0]], ('a',), '1')
        with self.assertRaises(ValueError):
            tempo._read_phase(self.root, np.array(['a']))

    def test_duplicate_and_extra_barcodes_are_rejected(self):
        for ids in [('a', 'a'), ('a', 'extra')]:
            with self.subTest(ids=ids):
                self.posterior([[1, 0, 0, 0], [0, 1, 0, 0]], ids)
                with self.assertRaises(ValueError):
                    tempo._read_phase(self.root, np.array(['a', 'b']))

    def test_invalid_or_uninformative_probabilities_are_rejected(self):
        for values in [[0, 0, 0, 0], [1, -1, 0, 1], [float('nan'), 1, 0, 0], [1, 1, 1, 1]]:
            with self.subTest(values=values):
                self.posterior([values], ('a',))
                with self.assertRaises(ValueError):
                    tempo._read_phase(self.root, np.array(['a']))

    def test_noncontiguous_bins_are_rejected(self):
        path = self.posterior([[1, 0, 0, 0]], ('a',))
        path.write_text(path.read_text().replace('bin_2', 'bin_8'))
        with self.assertRaises(ValueError):
            tempo._read_phase(self.root, np.array(['a']))

    def test_leading_zero_barcodes_are_preserved(self):
        self.posterior([[1, 0, 0, 0]], ('001',))
        np.testing.assert_allclose(tempo._read_phase(self.root, np.array(['001'])), [0], atol=1e-12)

    def test_clockvae_rejects_invalid_batch_before_creating_output(self):
        with self.assertRaises(ValueError):
            clockvae.run_clockvae(None, None, None, self.root / 'output', 0, 'cpu', sys.executable)
        self.assertFalse((self.root / 'output').exists())

    def test_clockvae_stages_identical_cell_ids_without_truth(self):
        ids = np.array(['001', 'sample,2', 'sample"3'])
        data = dict(row_id=ids, x_rna=np.ones((3, 2)), x_atac=np.ones((3, 4)),
                    cell_type_id=np.array([0, 1, 0]), condition_id=np.array([0, 0, 1]))
        for filename in ('input.npz', 'checkpoint.pt', 'inference.py'):
            (self.root / filename).touch()

        def inference(command, check):
            staged = Path(command[command.index('--data_dir') + 1])
            self.assertEqual(np.load(staged / 'cell_ids.npy', allow_pickle=False).tolist(), ids.tolist())
            with (staged / 'cell_metadata.csv').open(encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row['cell_id'] for row in rows], list(ids))
            self.assertEqual({p.name for p in staged.iterdir()},
                             {'x_rna.npy', 'x_atac.npy', 'ct_labels.npy', 'condition_ids.npy',
                              'cell_ids.npy', 'cell_metadata.csv'})
            native = Path(command[command.index('--out') + 1])
            native.mkdir()
            np.save(native / 'stage1_phases.npy', np.array([0.0, 1.0, 2.0]))
            np.save(native / 'stage1_kappa.npy', np.ones(3))

        with patch.object(clockvae, 'load_method_input', return_value=data), \
             patch.object(clockvae.subprocess, 'run', side_effect=inference):
            output = clockvae.run_clockvae(self.root / 'input.npz', self.root / 'checkpoint.pt',
                                           self.root / 'inference.py', self.root / 'output', 2,
                                           'cpu', sys.executable)
        with (output / 'predictions.csv').open(encoding='utf-8', newline='') as handle:
            self.assertEqual([row['row_id'] for row in csv.DictReader(handle)], list(ids))

    def test_clockvae_uses_module_entry_for_packaged_inference(self):
        runner = self.root / 'chronoregnet_stage1' / 'infer.py'
        runner.parent.mkdir()
        runner.touch()
        for name in ('input.npz', 'checkpoint.pt'):
            (self.root / name).touch()
        data = dict(row_id=np.array(['a', 'b']), x_rna=np.ones((2, 2)),
                    x_atac=np.ones((2, 2)), cell_type_id=np.array([0, 0]),
                    condition_id=np.array([0, 0]))

        def inference(command, check, **kwargs):
            if command[1] == '-c':
                return types.SimpleNamespace(stdout=str(runner) + '\n')
            self.assertEqual(command[:3], [sys.executable, '-m', 'chronoregnet_stage1.infer'])
            native = Path(command[command.index('--out') + 1])
            native.mkdir()
            np.save(native / 'stage1_phases.npy', np.array([0.0, 1.0]))
            np.save(native / 'stage1_kappa.npy', np.array([1.0, 1.0]))

        with patch.object(clockvae, 'load_method_input', return_value=data), \
             patch.object(clockvae.subprocess, 'run', side_effect=inference):
            clockvae.run_clockvae(self.root / 'input.npz', self.root / 'checkpoint.pt',
                                  runner, self.root / 'output', 1, 'cpu', sys.executable)

    def test_clockvae_rejects_mismatched_installed_module(self):
        runner = self.root / 'chronoregnet_stage1' / 'infer.py'
        runner.parent.mkdir()
        runner.touch()
        for name in ('input.npz', 'checkpoint.pt'):
            (self.root / name).touch()
        with patch.object(clockvae.subprocess, 'run',
                          return_value=types.SimpleNamespace(stdout=str(self.root / 'other.py'))):
            with self.assertRaisesRegex(RuntimeError, 'differs from the registered runner'):
                clockvae.run_clockvae(self.root / 'input.npz', self.root / 'checkpoint.pt',
                                      runner, self.root / 'output', 1, 'cpu', sys.executable)
        self.assertFalse((self.root / 'output').exists())

    def test_cyclum_fits_selected_model_before_prediction(self):
        events = []

        class AutoTune:
            def __init__(self, data, **kwargs):
                self.trained = False
                events.append('select')

            def train(self, data, epochs, **kwargs):
                self.trained = True
                events.append('fit')
                return types.SimpleNamespace(history={'loss': [1.0] * epochs})

            def predict_pseudotime(self, data):
                if not self.trained:
                    raise AssertionError('An untrained selected model was used for prediction')
                events.append('predict')
                return np.arange(len(data)) / len(data) * 2 * np.pi

        class PCA:
            def __init__(self, **kwargs):
                pass

            def fit_transform(self, data):
                return data

        tensorflow = types.ModuleType('tensorflow')
        tensorflow.random = types.SimpleNamespace()
        tensorflow.set_random_seed = lambda seed: events.append('seed')
        tuning = types.ModuleType('cyclum.tuning')
        tuning.CyclumAutoTune = AutoTune
        decomposition = types.ModuleType('sklearn.decomposition')
        decomposition.PCA = PCA
        for name in ('input.npz', 'genes.txt', 'prior.tsv'):
            (self.root / name).touch()
        data = dict(x_rna=np.ones((6, 3)), row_id=np.array(list('abcdef')))
        modules = {'tensorflow': tensorflow, 'cyclum.tuning': tuning, 'sklearn.decomposition': decomposition}
        with patch.dict(sys.modules, modules), patch.object(cyclum, 'load_method_input', return_value=data), \
             patch.object(cyclum, 'load_gene_names', return_value=list('ABC')), \
             patch.object(cyclum, 'load_acrophase_prior', return_value=[]), \
             patch.object(cyclum, 'align_with_acrophase_prior', side_effect=lambda x, *args: (x, {})):
            output = cyclum.run_cyclum(self.root / 'input.npz', self.root / 'genes.txt', self.root / 'prior.tsv',
                                      self.root / 'output', 3, 2, 42)
        self.assertEqual(events, ['seed', 'select', 'fit', 'predict'])
        manifest = json.loads((output / 'method_manifest.json').read_text())
        self.assertTrue(manifest['final_fit_completed'])
        self.assertEqual(len(pd.read_csv(output / 'training_loss.csv')), 2)


if __name__ == '__main__':
    unittest.main()
