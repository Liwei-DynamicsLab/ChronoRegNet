import argparse
import copy
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from chronoregnet.clockvae.config import ModelConfig, TrainConfig, SPECIES_CONFIG
from chronoregnet.clockvae.inference.decoder_export import export_latent_package
from chronoregnet.clockvae.inference.latent import infer_latent, load_model
from chronoregnet.clockvae.infer import run as run_inference
from chronoregnet.clockvae.model import ClockVAE
from chronoregnet.clockvae.train import train


class PackageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.config = ModelConfig(hidden_dims=[8], dropout=0.0)
        self.training = TrainConfig(modality_dropout=0.0)
        self.model = ClockVAE.from_train_config(self.config, self.training, n_conditions=1).eval()

    def checkpoint(self, path):
        torch.save(dict(model_cfg=self.config, train_cfg=self.training,
                        n_conditions=1, model_state_dict=self.model.state_dict(), epoch=1), path)

    def assert_checkpoint_prediction(self, path):
        restored, _, device = load_model(str(path), 'cpu')
        inputs = np.ones((3, self.config.rna_dim), dtype=np.float32)
        labels = np.zeros(3, dtype=np.int64)
        expected = infer_latent(self.model, inputs, inputs, labels, labels, device=device)
        actual = infer_latent(restored, inputs, inputs, labels, labels, device=device)
        np.testing.assert_array_equal(expected['pred_rad'], actual['pred_rad'])
        np.testing.assert_array_equal(expected['kappa'], actual['kappa'])
        return actual

    def test_current_checkpoint_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.checkpoint(root / 'model.pt')
            result = self.assert_checkpoint_prediction(root / 'model.pt')
            export_latent_package(result, ['a', 'b', 'c'], str(root / 'output'))
            self.assertTrue((root / 'output/stage1_phases.npy').is_file())

    def test_dynamic_marker_buffers_restore_without_changing_species_defaults(self):
        defaults = copy.deepcopy(SPECIES_CONFIG)
        self.model.anchor_idx = torch.arange(67, dtype=torch.long)
        self.model.peak_phases = torch.empty(0, dtype=torch.float32)
        self.training.lambda_clock = 0.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'dynamic.pt'
            self.checkpoint(path)
            restored, _, _ = load_model(str(path), 'cpu')
            torch.testing.assert_close(restored.anchor_idx, self.model.anchor_idx, rtol=0, atol=0)
            torch.testing.assert_close(restored.peak_phases, self.model.peak_phases, rtol=0, atol=0)
            self.assert_checkpoint_prediction(path)
        self.assertEqual(defaults, SPECIES_CONFIG)

    def test_dynamic_nonempty_peak_buffers_restore_exactly(self):
        self.model.anchor_idx = torch.tensor([1, 4, 7], dtype=torch.long)
        self.model.peak_phases = torch.tensor([0.2, 1.7, 5.9], dtype=torch.float32)
        self.training.lambda_clock = 0.5
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'dynamic.pt'
            self.checkpoint(path)
            restored, _, _ = load_model(str(path), 'cpu')
            self.assertTrue(torch.equal(restored.anchor_idx, self.model.anchor_idx))
            self.assertTrue(torch.equal(restored.peak_phases, self.model.peak_phases))
            self.assert_checkpoint_prediction(path)

    def test_invalid_dynamic_buffers_are_rejected(self):
        cases = (
            (torch.tensor([-1]), torch.empty(0), 0.0, 'in-range'),
            (torch.tensor([self.config.rna_dim]), torch.empty(0), 0.0, 'in-range'),
            (torch.tensor([0, 0]), torch.empty(0), 0.0, 'unique'),
            (torch.tensor([0.0]), torch.empty(0), 0.0, 'int64'),
            (torch.tensor([[0]]), torch.empty(0), 0.0, 'one-dimensional'),
            (torch.tensor([0]), torch.tensor([float('nan')]), 0.0, 'finite'),
            (torch.tensor([0, 1]), torch.tensor([0.2]), 0.0, 'align'),
            (torch.tensor([0]), torch.empty(0), 0.5, 'active clock-gene'),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.pt'
            for indices, phases, strength, message in cases:
                with self.subTest(message=message):
                    self.model.anchor_idx = indices
                    self.model.peak_phases = phases
                    self.training.lambda_clock = strength
                    self.checkpoint(path)
                    with self.assertRaisesRegex(ValueError, message):
                        load_model(str(path), 'cpu')

    def test_other_state_mismatches_remain_strict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.pt'
            for error in ('shape', 'missing', 'unexpected'):
                with self.subTest(error=error):
                    state = self.model.state_dict()
                    name = next(iter(dict(self.model.named_parameters())))
                    if error == 'shape':
                        state[name] = state[name][:1]
                    elif error == 'missing':
                        del state[name]
                    else:
                        state['unexpected_parameter'] = torch.zeros(1)
                    torch.save(dict(model_cfg=self.config, train_cfg=self.training,
                                    n_conditions=1, model_state_dict=state), path)
                    with self.assertRaises(RuntimeError):
                        load_model(str(path), 'cpu')

    def test_installed_inference_exports_aligned_cell_axis(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data'
            data.mkdir()
            self.checkpoint(root / 'model.pt')
            cells = np.array(['cell_a', 'cell_b', 'cell_c'])
            np.save(data / 'x_rna.npy', np.ones((3, self.config.rna_dim), dtype=np.float32))
            np.save(data / 'x_atac.npy', np.ones((3, self.config.ga_dim), dtype=np.float32))
            np.save(data / 'ct_labels.npy', np.zeros(3, dtype=np.int64))
            np.save(data / 'cell_ids.npy', cells)
            metadata = root / 'cell_metadata.csv'
            metadata.write_text('cell_id\n' + '\n'.join(cells) + '\n', encoding='utf-8')
            output = root / 'output'
            run_inference(argparse.Namespace(
                ckpt=root / 'model.pt', data_dir=data, cell_metadata=metadata,
                cell_id_col='cell_id', out=output, batch_size=2, device='cpu'))
            manifest = json.loads((output / 'inference_manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(manifest['cell_axis_verified'])
            self.assertEqual(np.load(output / 'stage1_phases.npy').shape, (3,))

    def test_legacy_checkpoint_without_global_src_package(self):
        for module_name in ('src.config', 'src.stage1.config', 'stage1.config', 'chronoregnet_stage1.config'):
            with self.subTest(module=module_name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'legacy.pt'
                aliases = {}
                parts = module_name.split('.')
                for length in range(1, len(parts) + 1):
                    name = '.'.join(parts[:length])
                    aliases[name] = types.ModuleType(name)
                aliases[module_name].ModelConfig = ModelConfig
                aliases[module_name].TrainConfig = TrainConfig
                old_model_module, old_train_module = ModelConfig.__module__, TrainConfig.__module__
                try:
                    with patch.dict(sys.modules, aliases):
                        ModelConfig.__module__ = TrainConfig.__module__ = module_name
                        self.checkpoint(path)
                finally:
                    ModelConfig.__module__, TrainConfig.__module__ = old_model_module, old_train_module
                self.assert_checkpoint_prediction(path)

    def test_liver_entry_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with self.assertRaisesRegex(ValueError, 'supports synthetic inputs only'):
                train(argparse.Namespace(data_mode='real', run_dir=str(output)))
            self.assertFalse(output.exists())

    def test_package_entry_modules_import(self):
        for module in ('train', 'infer'):
            self.assertTrue(callable(importlib.import_module(f'chronoregnet.clockvae.{module}').main))


if __name__ == '__main__':
    unittest.main()
