"""Train and evaluate ClockVAE on 1,000 invented cells using the full schedule."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys

import chronoregnet
import numpy as np
import pandas as pd
import torch

from generate import file_record, generate
from chronoregnet.clockvae import train
from chronoregnet.clockvae.config import get_model_config, get_train_config


TRAINING = {
    "lambda_rna": 1.0, "lambda_atac": 0.4, "lambda_kl": 0.1,
    "lambda_reg": 0.3, "lambda_anch": 0.1, "kappa_zt": 0.0,
    "lambda_cons": 0.15, "lambda_unif": 0.0001, "lambda_clock": 0.0,
    "max_epochs": 150, "kl_warmup_epochs": 30, "kl_warmup_type": "cosine",
    "batch_size": 128, "patience": 12, "modality_dropout": 0.1,
    "lr": 1e-4, "weight_decay": 0.0, "eval_every": 2, "val_ratio": 0.5,
}
MODEL = {"hidden_dims": [512, 256, 128], "dropout": 0.15,
         "ct_embed_dim": 16, "cond_embed_dim": 8}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configurations():
    if any(key.startswith("ABLATION_") for key in os.environ):
        raise RuntimeError("Remove ABLATION_* environment overrides before running this example")
    model, training = get_model_config("mouse"), get_train_config("mouse")
    for config, expected in ((model, MODEL), (training, TRAINING)):
        for name, value in expected.items():
            if getattr(config, name) != value:
                raise ValueError(f"Registered configuration differs: {name}")
    return model.__dict__, training.__dict__


def sources():
    package = Path(chronoregnet.__file__).resolve().parent
    records = {"chronoregnet/" + path.relative_to(package).as_posix(): file_record(path)
               for path in sorted(package.rglob("*.py"))}
    for path in (Path(__file__), Path(__file__).with_name("generate.py")):
        records["example/" + path.name] = file_record(path)
    records["palette.json"] = file_record(package / "_execution/palette.json")
    return records


def command(root, name, arguments):
    argv = [sys.executable, "-m", "chronoregnet", *map(str, arguments)]
    log_path = root / "commands.json"
    records = read_json(log_path) if log_path.exists() else []
    records.append({"name": name, "command": argv})
    write_json(log_path, records)
    environment = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    with (root / f"{name}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(argv, env=environment, stdout=log, stderr=subprocess.STDOUT)
    records[-1]["returncode"] = result.returncode
    write_json(log_path, records)
    if result.returncode:
        raise RuntimeError(f"{name} failed; inspect {root / (name + '.log')}")


def verify_inputs(root):
    protocol = read_json(root / "protocol.json")
    model, training = configurations()
    if protocol["model"] != model or protocol["training"] != training or protocol["sources"] != sources():
        raise ValueError("Configuration or source changed after preparation")
    for relative, expected in protocol["inputs"].items():
        if file_record(root / relative) != expected:
            raise ValueError(f"Input changed: {relative}")
    return protocol


def confirm_review(directory, confirmed):
    if not confirmed:
        raise RuntimeError(f"Inspect {directory / 'checkpoint_figure.png'} before confirming visual review")
    qa = read_json(directory / "visual_qa_report.json")
    qa.update(status="PASS_OPERATOR_VISUAL_REVIEW", visual_inspection="confirmed_by_operator",
              scientific_accuracy_accepted=False)
    write_json(directory / "visual_qa_report.json", qa)
    (directory / "decision.md").write_text(
        "PASS: operator confirmed this example diagnostic was visually reviewed.\n"
        "This permits the next example step, not scientific or biological acceptance.\n", encoding="utf-8")


def prepare_history_plot(root):
    history = pd.read_csv(root / "phase/training_history.csv")
    observed = ((history.epoch - 1) % TRAINING["eval_every"] == 0) | (history.epoch == history.epoch.max())
    if not np.isfinite(history.trn_loss).all() or not np.isfinite(history.loc[observed, "val_loss"]).all():
        raise ValueError("Non-finite loss at an evaluated epoch")
    history.loc[observed].to_csv(root / "phase/training_history_for_plot.csv", index=False)


def prepare(root, seed):
    model, training = configurations()
    root.mkdir(parents=True, exist_ok=False)
    data = generate(root / "data", seed)
    for modality in ("rna", "atac"):
        raw = np.load(data / f"x_{modality}_raw.npy").astype(np.float64)
        if raw.shape != (1000, 2000) or not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError(f"Invalid {modality} counts")
        normalized = np.log1p(1e4 * raw / np.maximum(raw.sum(axis=1), 1)[:, None]).astype(np.float32)
        np.save(data / f"x_{modality}.npy", normalized)
    manifest = read_json(data / "fixture_manifest.json")
    manifest.update(preprocessing="log1p(10000 * counts / selected-feature row sum), separately per modality",
                    derivatives=["x_rna.npy", "x_atac.npy"],
                    files={path.name: file_record(path) for path in sorted(data.iterdir())
                           if path.name != "fixture_manifest.json"})
    write_json(data / "fixture_manifest.json", manifest)
    dataset = train.load_synthetic_data_full(str(data))
    train_idx, val_idx = train.split_by_celltype(dataset, val_ratio=0.5, seed=seed)
    np.save(root / "train_idx.npy", train_idx)
    np.save(root / "val_idx.npy", val_idx)
    frame = pd.read_csv(data / "cell_metadata.csv")
    frame["reference_phase_h"] = np.load(data / "theta_true.npy").astype(np.float64) * 12 / np.pi
    frame["predicted_phase_h"] = frame.sample_zt_h
    frame["split"] = "train"
    frame.loc[val_idx, "split"] = "validation"
    frame.to_csv(root / "reference_phases.csv", index=False)
    protocol = {
        "status": "PREPARED_PENDING_VISUAL_REVIEW", "seed": seed, "device": "cpu",
        "model": model, "training": training, "sources": sources(),
        "learning_rate_schedule": {"warmup_epochs": 10, "start_factor": 0.1, "cosine_min_lr": 1e-6},
        "true_phase_available_to_training": False,
        "checkpoint_selection": "Minimum validation total loss after the 30-epoch KL warm-up",
        "scope": "Full ClockVAE training configuration on invented data; not manuscript reproduction",
        "limitations": ["Fixed 27 named synthetic features; no biological feature-panel discovery",
                        "The manuscript cohorts used seed 42", "CPU execution",
                        "No post-hoc phase calibration or biological-performance acceptance"],
        "inputs": {path.relative_to(root).as_posix(): file_record(path)
                   for path in sorted(root.rglob("*")) if path.is_file()},
    }
    write_json(root / "protocol.json", protocol)
    command(root, "input_plot", ["plot", "phase", "--input", root / "reference_phases.csv",
            "--output-dir", root / "input_visualization", "--seed", seed])
    print(f"Prepared 1,000 cells. Inspect {root / 'input_visualization/checkpoint_figure.png'}.")


def fit(root, reviewed):
    protocol = verify_inputs(root)
    if protocol["status"] != "PREPARED_PENDING_VISUAL_REVIEW" or (root / "phase").exists():
        raise FileExistsError("Training requires a prepared, unused output directory")
    confirm_review(root / "input_visualization", reviewed)
    torch.set_num_threads(2)
    arguments = ["--data_dir", str(root / "data"), "--run_dir", str(root / "phase"),
                 "--species", "mouse", "--seed", str(protocol["seed"]), "--device", "cpu",
                 "--epochs", "150", "--batch-size", "128", "--hidden-dims", "512", "256", "128",
                 "--kl-warmup-epochs", "30", "--lambda_reg", "0.3", "--lambda_anch", "0.1", "--kappa_zt", "0"]
    protocol.update(status="TRAINING", training_arguments=arguments,
                    training_entry="chronoregnet.clockvae.train.train; generating truth masked in loader")
    write_json(root / "protocol.json", protocol)
    commands = read_json(root / "commands.json")
    commands.append({"name": "training", "command": [sys.executable, str(Path(__file__).resolve()),
                     "train", "--root", str(root), "--input-reviewed"], "training_arguments": arguments})
    write_json(root / "commands.json", commands)
    original_loader = train.load_synthetic_data_full

    def masked_loader(*args, **kwargs):
        dataset = original_loader(*args, **kwargs)
        dataset.theta_true.fill_(-1)
        return dataset

    train.load_synthetic_data_full = masked_loader
    try:
        with (root / "training.log").open("w", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                train.train(train.parse_args(arguments))
        if not np.array_equal(np.load(root / "phase/val_idx.npy"), np.load(root / "val_idx.npy")):
            raise ValueError("The prepared validation split changed during training")
        prepare_history_plot(root)
    except Exception:
        protocol["status"] = "TRAINING_FAILED"
        commands[-1]["returncode"] = 1
        write_json(root / "commands.json", commands)
        write_json(root / "protocol.json", protocol)
        raise
    finally:
        train.load_synthetic_data_full = original_loader
    commands[-1]["returncode"] = 0
    write_json(root / "commands.json", commands)
    protocol.update(status="FIT_COMPLETE_PENDING_VISUAL_REVIEW",
                    history_plot_derivation="The plotting table retains evaluated epochs only; the complete original history is retained. No evaluated non-finite loss is hidden.",
                    training_outputs={name: file_record(root / "phase" / name)
                                      for name in ("metrics.json", "training_history.csv", "training_history_for_plot.csv",
                                                   "checkpoints/best_model.pt")})
    write_json(root / "protocol.json", protocol)
    command(root, "training_plot", ["plot", "history", "--input", root / "phase/training_history_for_plot.csv",
            "--output-dir", root / "phase/visualization", "--reference-epoch", "31", "--seed", protocol["seed"]])
    print(f"Training complete. Inspect {root / 'phase/visualization/checkpoint_figure.png'}.")


def evaluate(root, reviewed):
    protocol = verify_inputs(root)
    if protocol["status"] != "FIT_COMPLETE_PENDING_VISUAL_REVIEW":
        raise RuntimeError("Complete training before evaluation")
    for name, expected in protocol["training_outputs"].items():
        if file_record(root / "phase" / name) != expected:
            raise ValueError(f"Training output changed: {name}")
    metrics = read_json(root / "phase/metrics.json")
    if metrics["best_epoch"] < 31 or metrics["theta_true_used_for_selection"]:
        raise ValueError("Checkpoint-selection contract failed")
    if (root / "inference").exists() or (root / "evaluation").exists():
        raise FileExistsError("Inference and evaluation outputs must be new")
    confirm_review(root / "phase/visualization", reviewed)
    command(root, "inference", ["phase", "infer", "--ckpt", root / "phase/checkpoints/best_model.pt",
            "--data_dir", root / "data", "--cell_metadata", root / "data/cell_metadata.csv",
            "--out", root / "inference", "--device", "cpu"])
    phase = np.load(root / "inference/stage1_phases.npy").astype(np.float64)
    kappa = np.load(root / "inference/stage1_kappa.npy")
    frame = pd.read_csv(root / "reference_phases.csv")
    if (phase.shape != (1000,) or kappa.shape != (1000,) or not np.isfinite(phase).all()
            or not np.isfinite(kappa).all() or (kappa < 0).any()
            or not np.array_equal(np.load(root / "inference/cell_ids.npy"), frame.cell_id.to_numpy())):
        raise ValueError("Invalid inference values or cell alignment")
    frame["predicted_phase_h"] = np.mod(phase, 2 * np.pi) * 12 / np.pi
    frame["posterior_kappa"] = kappa
    summaries = []
    for method, column in (("ClockVAE", "predicted_phase_h"), ("sampleZT", "sample_zt_h")):
        error = (frame[column] - frame.reference_phase_h + 12) % 24 - 12
        frame[f"{method}_error_h"] = error
        for split in ("train", "validation"):
            selected = error[frame.split == split].to_numpy()
            summaries.append({"method": method, "split": split, "cells": len(selected),
                              "mae_h": float(np.abs(selected).mean()),
                              "rmse_h": float(np.sqrt(np.mean(selected**2)))})
    output = root / "evaluation"
    output.mkdir()
    frame.to_csv(output / "phase_predictions.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "phase_metrics.csv", index=False)
    frame.loc[frame.split == "validation"].to_csv(output / "validation_phases.csv", index=False)
    command(root, "evaluation_plot", ["plot", "phase", "--input", output / "validation_phases.csv",
            "--output-dir", output / "visualization", "--seed", protocol["seed"]])
    write_json(output / "evaluation.json", {
        "status": "EVALUATION_COMPLETE_REVIEW_REQUIRED", "selected_epoch": metrics["best_epoch"],
        "summary": summaries, "phase_calibration": "None", "scientific_accuracy_accepted": False,
        "protocol": file_record(root / "protocol.json"),
        "outputs": {path.relative_to(output).as_posix(): file_record(path)
                    for path in sorted(output.rglob("*")) if path.is_file()},
    })
    print(pd.DataFrame(summaries).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prepare", "train", "evaluate"):
        subparser = modes.add_parser(mode)
        subparser.add_argument("--root", type=Path, required=True)
        if mode == "prepare":
            subparser.add_argument("--seed", type=int, default=20261207)
        elif mode == "train":
            subparser.add_argument("--input-reviewed", action="store_true")
        else:
            subparser.add_argument("--training-reviewed", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "prepare":
        prepare(root, args.seed)
    elif args.mode == "train":
        fit(root, args.input_reviewed)
    else:
        evaluate(root, args.training_reviewed)


if __name__ == "__main__":
    main()
