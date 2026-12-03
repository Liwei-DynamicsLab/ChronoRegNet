import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from chronoregnet.clockvae.config import ModelConfig, TrainConfig, enforce_modality_loss_contract
from chronoregnet.clockvae.data_loader import CircadianDataset, load_synthetic_data_full
from chronoregnet.clockvae.infer import parse_args as parse_infer_args, run as run_inference
from chronoregnet.clockvae.inference.latent import infer_latent, load_model
from chronoregnet.clockvae.model import ClockVAE
from chronoregnet.clockvae.train import parse_args as parse_train_args, train_epoch, validate


class OptionalAtacTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.config = ModelConfig(hidden_dims=[8], dropout=0.0)
        self.rna = np.random.default_rng(7).uniform(0, 2, (6, self.config.rna_dim)).astype(np.float32)
        self.labels = np.zeros(6, dtype=np.int64)
        self.times = np.arange(6, dtype=np.float32) * 4

    def write_inputs(self, root):
        for name, values in {
            "x_rna": self.rna, "ct_labels": self.labels,
            "sample_ids": np.arange(6), "sample_zt": self.times,
            "theta_true": self.times * np.pi / 12,
            "cell_ids": np.array([f"cell_{i}" for i in range(6)]),
        }.items():
            np.save(root / f"{name}.npy", values)
        (root / "metadata.csv").write_text(
            "cell_id\n" + "\n".join(f"cell_{i}" for i in range(6)) + "\n", encoding="utf-8")

    def checkpoint(self, root, paired):
        training = TrainConfig(use_atac=paired, use_poe=paired, modality_dropout=0.0)
        enforce_modality_loss_contract(training)
        model = ClockVAE.from_train_config(self.config, training).eval()
        path = root / "model.pt"
        torch.save({"model_cfg": self.config, "train_cfg": training, "n_conditions": 1,
                    "model_state_dict": model.state_dict()}, path)
        return model, path

    def arguments(self, root, checkpoint, rna_only=False):
        return argparse.Namespace(ckpt=checkpoint, data_dir=root, cell_metadata=root / "metadata.csv",
                                  cell_id_col="cell_id", out=root / "prediction", batch_size=3,
                                  device="cpu", rna_only=rna_only)

    def test_loader_requires_explicit_rna_only_and_retains_time_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_inputs(root)
            with self.assertRaisesRegex(FileNotFoundError, "x_atac.npy"):
                load_synthetic_data_full(str(root))
            dataset = load_synthetic_data_full(str(root), use_atac=False)
            self.assertFalse(dataset.has_atac)
            self.assertEqual(dataset.x_atac.shape, (6, 0))
            self.assertIsNone(dataset.x_atac_raw)
            np.testing.assert_array_equal(dataset.sample_zt.numpy(), self.times)
            np.testing.assert_array_equal(dataset.theta_true.numpy(), self.times * np.pi / 12)
            (root / "sample_zt.npy").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "sample_zt.npy"):
                load_synthetic_data_full(str(root), use_atac=False)

    def test_absent_atac_is_not_an_observed_empty_matrix(self):
        arguments = (self.labels, self.labels, np.arange(6), self.times)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            CircadianDataset(self.rna, np.empty((6, 0)), *arguments)
        with self.assertRaisesRegex(ValueError, "Raw and processed"):
            CircadianDataset(self.rna, None, *arguments, x_atac_raw=self.rna)

    def test_rna_only_training_and_validation_have_no_atac_measurements(self):
        dataset = CircadianDataset(self.rna, None, self.labels, self.labels,
                                   np.arange(6), self.times, self.times * np.pi / 12)
        training = TrainConfig(use_atac=False, use_poe=False, modality_dropout=0.0)
        enforce_modality_loss_contract(training)
        model = ClockVAE.from_train_config(self.config, training)
        loader = DataLoader(dataset, batch_size=6)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        training_metrics = train_epoch(model, loader, optimizer, training, 1, torch.device("cpu"),
                                       np.random.default_rng(7), model.anchor_idx, model.peak_phases)
        validation_metrics = validate(model, loader, training, 1, torch.device("cpu"),
                                      model.anchor_idx, model.peak_phases)
        for metrics in (training_metrics, validation_metrics):
            self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
            self.assertEqual(metrics["l_atac"], 0.0)
            self.assertNotIn("atac_rmse", metrics)
            self.assertNotIn("atac_nll", metrics)
        self.assertIsNone(model.atac_encoder)
        self.assertIsNone(model.atac_decoder)

    def test_rna_only_checkpoint_inference_is_automatic_and_strict(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_inputs(root)
            model, checkpoint = self.checkpoint(root, paired=False)
            restored, _, device = load_model(str(checkpoint), "cpu")
            self.assertEqual(restored.model_cfg.ga_dim, self.config.ga_dim)
            expected = infer_latent(model, self.rna, None, self.labels, batch_size=3, device=device)
            run_inference(self.arguments(root, checkpoint))
            np.testing.assert_array_equal(np.load(root / "prediction/stage1_phases.npy"),
                                          expected["pred_rad"])
            self.assertTrue(np.isnan(expected["mu_atac"]).all())
            manifest = json.loads((root / "prediction/inference_manifest.json").read_text())
            self.assertEqual(manifest["input_modalities"], ["RNA"])
            self.assertEqual(manifest["checkpoint_modalities"], ["RNA"])
            self.assertFalse(any("x_atac" in name for name in manifest["inputs"]))

    def test_paired_checkpoint_requires_explicit_rna_only_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_inputs(root)
            model, checkpoint = self.checkpoint(root, paired=True)
            with self.assertRaisesRegex(FileNotFoundError, "--rna-only"):
                run_inference(self.arguments(root, checkpoint))
            self.assertFalse((root / "prediction").exists())
            run_inference(self.arguments(root, checkpoint, rna_only=True))
            expected = infer_latent(model, self.rna, None, self.labels, batch_size=3)
            np.testing.assert_array_equal(np.load(root / "prediction/stage1_phases.npy"),
                                          expected["pred_rad"])
            manifest = json.loads((root / "prediction/inference_manifest.json").read_text())
            self.assertEqual(manifest["checkpoint_modalities"], ["RNA", "ATAC"])
            self.assertTrue(manifest["rna_only_override"])

    def test_paired_predictions_equal_direct_model_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            model, _ = self.checkpoint(Path(directory), paired=True)
            result = infer_latent(model, self.rna, self.rna, self.labels, batch_size=6)
            with torch.no_grad():
                prediction = model(torch.from_numpy(self.rna), torch.from_numpy(self.rna),
                                   torch.from_numpy(self.labels), torch.from_numpy(self.labels))
            np.testing.assert_array_equal(result["pred_rad"], prediction["theta_hat"].numpy().ravel())

    def test_cli_flags_are_explicit(self):
        training = parse_train_args(["--data_dir", "input", "--run_dir", "run", "--rna-only"])
        inference = parse_infer_args(["--ckpt", "model.pt", "--data_dir", "input",
                                      "--cell_metadata", "metadata.csv", "--out", "result", "--rna-only"])
        self.assertTrue(training.rna_only)
        self.assertTrue(inference.rna_only)


if __name__ == "__main__":
    unittest.main()
