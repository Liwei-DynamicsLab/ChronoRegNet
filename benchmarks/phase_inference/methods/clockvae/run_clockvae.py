"""Benchmark adapter for frozen ClockVAE inference on the v31 method input."""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH_ROOT))

from benchmark_core import (  # noqa: E402
    SCHEMA_VERSION,
    load_method_input,
    require_new_directory,
    sha256_file,
    write_json,
    write_predictions,
)


def run_clockvae(
    method_input: Path,
    checkpoint: Path,
    production_runner: Path,
    output: Path,
    batch_size: int,
    device: str,
    python: str,
) -> Path:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    method_input = method_input.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    production_runner = production_runner.resolve(strict=True)
    packaged_runner = (
        production_runner.name == "infer.py"
        and production_runner.parent.name == "chronoregnet_stage1"
    )
    if packaged_runner:
        probe = subprocess.run(
            [python, "-c", "import importlib.util; print(importlib.util.find_spec('chronoregnet_stage1.infer').origin)"],
            check=True, capture_output=True, text=True,
        )
        if Path(probe.stdout.strip()).resolve() != production_runner:
            raise RuntimeError("Installed ClockVAE inference module differs from the registered runner")
    data = load_method_input(method_input)
    output = require_new_directory(output)
    with tempfile.TemporaryDirectory(prefix="stage1_benchmark_clockvae_") as temporary:
        staged = Path(temporary)
        np.save(staged / "x_rna.npy", data["x_rna"])
        np.save(staged / "x_atac.npy", data["x_atac"])
        np.save(staged / "ct_labels.npy", data["cell_type_id"])
        np.save(staged / "condition_ids.npy", data["condition_id"])
        np.save(staged / "cell_ids.npy", data["row_id"].astype(str))
        with (staged / "cell_metadata.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["cell_id"])
            writer.writerows((cell_id,) for cell_id in data["row_id"])
        native = output / "native_inference"
        runner_command = (
            [python, "-m", "chronoregnet_stage1.infer"]
            if packaged_runner
            else [python, str(production_runner)]
        )
        command = [
            *runner_command, "--ckpt", str(checkpoint),
            "--data_dir", str(staged), "--cell_metadata", str(staged / "cell_metadata.csv"),
            "--out", str(native), "--batch_size", str(batch_size), "--device", device,
        ]
        subprocess.run(command, check=True)
    phase_file = native / "stage1_phases.npy"
    kappa_file = native / "stage1_kappa.npy"
    if not phase_file.is_file() or not kappa_file.is_file():
        raise FileNotFoundError("Production ClockVAE runner did not emit phases and kappa")
    phase = np.load(phase_file, allow_pickle=False)
    kappa = np.load(kappa_file, allow_pickle=False)
    predictions = output / "predictions.csv"
    write_predictions(predictions, data["row_id"], phase, kappa)
    write_json(
        output / "method_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "technical_status": "PASS",
            "method": "ClockVAE",
            "mode": "frozen_checkpoint_inference",
            "truth_used": False,
            "inputs": {
                "method_input": {"path": str(method_input), "sha256": sha256_file(method_input)},
                "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
                "production_runner": {"path": str(production_runner), "sha256": sha256_file(production_runner)},
            },
            "parameters": {"batch_size": batch_size, "device": device, "python": python},
            "outputs": {"predictions.csv": {"sha256": sha256_file(predictions)}},
        },
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--production-runner", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_clockvae(args.input, args.checkpoint, args.production_runner, args.output, args.batch_size, args.device, args.python)


if __name__ == "__main__":
    main()
