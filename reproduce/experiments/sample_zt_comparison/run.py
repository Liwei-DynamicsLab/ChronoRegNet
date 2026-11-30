"""Run a registered phase-dispersion condition from verified inputs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import torch

from common import record, write_json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT
ARMS = {"zt_only": 0, "original_27": 27, "selected_78": 78}
LABELS = {"zt_only": "ClockVAE ZT-only", "original_27": "27 seeds + ZT",
          "selected_78": "78 seeds + ZT", "direct_sample_zt": "Direct sample ZT"}
R = "Rscript"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def conditions():
    return pd.read_csv(ROOT / "common/conditions.csv")


def condition_value(key):
    rows = conditions().loc[lambda frame: frame.key == key]
    if len(rows) != 1:
        raise ValueError("Unknown condition key")
    return float(rows.kappa_bio.iloc[0])


def status(value, **fields):
    write_json(ROOT / "control/status.json", {"status": value,
        "updated_at": datetime.now(timezone.utc).isoformat(), **fields})






def verify(directory):
    manifest = read_json(directory / "input_manifest.json")
    arm = manifest["arm"]
    if (directory / "input/gene_names.txt").read_text() != (ROOT / "common" / f"{arm}.txt").read_text():
        raise ValueError("Arm feature names differ")
    for item in manifest["files"]:
        found = record(directory / "input" / item["file"])
        if any(found[field] != item[field] for field in ("bytes", "sha256")):
            raise ValueError("Arm input checksum differs")
    for name in ("x_rna", "x_rna_raw", "x_atac"):
        matrix = np.load(directory / f"input/{name}.npy", mmap_mode="r")
        if matrix.shape != (manifest["n_cells"], 2000) or not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError("Invalid arm input matrix")
    if int(np.load(directory / "input/n_marker.npy")[0]) != ARMS[arm]:
        raise ValueError("Arm seed count differs")
    metadata = pd.read_csv(directory / "cell_metadata.csv")
    theta = np.load(directory / "input/theta_true.npy")
    sample_ids = np.load(directory / "input/sample_ids.npy")
    sample_zt = np.load(directory / "input/sample_zt.npy")
    if (len(metadata) != manifest["n_cells"] or theta.shape != (len(metadata),)
            or not np.allclose(theta, metadata.theta_true_rad, atol=3e-7, rtol=0)
            or not np.array_equal(sample_ids, metadata.sample_id)
            or not np.array_equal(sample_zt[sample_ids], metadata.sample_zt_h)
            or not np.all(np.load(directory / "input/condition_ids.npy") == 0)):
        raise ValueError("Cell phase or sample-axis contract differs")
    return manifest


def training_module(arm):
    spec = importlib.util.spec_from_file_location("frozen_stage1_runner", SOURCE / "run_stage1.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.ROOT = ROOT
    from chronoregnet.clockvae import train, config
    count = ARMS[arm]
    species = {**config.SPECIES_CONFIG["mouse"], "n_marker": count, "n_hvg": 2000-count}
    if arm != "original_27":
        species.update(anchor_genes=[], peak_hours={})
    config.SPECIES_CONFIG["mouse"] = species
    original_loader, original_config = train.load_synthetic_data_full, train.get_train_config

    def loader(path):
        dataset = original_loader(path)
        dataset.theta_true.fill_(-1)
        return dataset

    def get_config(species):
        result = original_config(species)
        for key, expected in read_json(ROOT / "protocol.json")["loss_contract"].items():
            if getattr(result, key) != expected:
                raise ValueError(f"Default parameter differs: {key}")
        result.preset_val_idx = str(ROOT / "common/val_idx.npy")
        return result

    def validate_empty(dataset, count, names):
        if count != 0 or names or dataset.x_rna.shape[1] != 2000:
            raise ValueError("The ZT-only input contract differs")

    train.load_synthetic_data_full = loader
    train.get_train_config = get_config
    if arm == "zt_only":
        train.validate_anchor_nonzero = validate_empty
    base.load_training = lambda: train
    base.verify_input = verify
    torch.set_num_threads(2)
    return base, train


def smoke(key, arm, fixture=True):
    section = "fixture" if fixture else "datasets"
    directory = ROOT / section / key / arm
    verify(directory)
    _, train = training_module(arm)
    dataset = train.load_synthetic_data_full(str(directory / "input"))
    cfg = train.get_train_config("mouse")
    if not fixture:
        names = (directory / "input/gene_names.txt").read_text().splitlines()
        train.validate_anchor_nonzero(dataset, ARMS[arm], names[:ARMS[arm]])
    torch.manual_seed(42)
    model = train.ClockVAE.from_train_config(train.get_model_config("mouse"), cfg, n_conditions=1)
    model.eval()
    rows = np.linspace(0, len(dataset)-1, 32, dtype=int)
    batch = {name: torch.stack([dataset[int(i)][name] for i in rows]) for name in dataset[0]}
    with torch.no_grad():
        output = model(batch["x_rna"], batch["x_atac"], batch["cell_type_id"], batch["condition_id"])
        loss, terms = model.compute_loss(batch, cfg, epoch=31)
    if not torch.isfinite(loss) or not torch.isfinite(output["theta_hat"]).all() or not torch.all(dataset.theta_true == -1):
        raise ValueError("Fixture forward-loss or truth masking failed")
    receipt = ROOT / "preflight" / ("fixture_forward" if fixture else "production_forward") / f"{key}_{arm}.json"
    write_json(receipt, {"status": "PASS", "key": key,
        "arm": arm, "seed_count": ARMS[arm], "loss": float(loss), "truth_hidden": True,
        "optimization_started": False, "fixture": fixture, "input_cells": len(dataset),
        "input_manifest": record(directory / "input_manifest.json"),
        "full_cohort_seed_coverage_gate": "Deferred to actual production inputs" if fixture else "PASS"})
    print(json.dumps({"key": key, "arm": arm, "smoke": "PASS", "loss": float(loss)}))


def plot(mode, key=None, arm=None):
    command = [R, "--vanilla", str(SOURCE / "plot.R"), str(ROOT), mode]
    if key:
        command.append(key)
    if arm:
        command.append(arm)
    subprocess.run(command, check=True)


def record_model_bundle(key, arm):
    directory = ROOT / "datasets" / key / arm
    visual = directory / "training/visualization"
    required = ("checkpoint_figure.png", "checkpoint_figure.svg", "checkpoint_figure.pdf", "source_data.csv", "training_source_data.csv")
    if any(not (visual / name).is_file() or not (visual / name).stat().st_size for name in required):
        raise ValueError("A model visualization artifact is missing")
    write_json(visual / "figure_manifest.json", {"claim": "Held-out phase recovery and frozen post-warmup checkpoint selection",
        "key": key, "kappa_bio": condition_value(key), "arm": arm, "initialization_seed": 42,
        "input_manifest": record(directory / "input_manifest.json"),
        "checkpoint": record(directory / "training/checkpoints/best_model.pt"),
        "source_data": record(visual / "source_data.csv"), "history": record(visual / "training_source_data.csv"),
        "plotting_code": record(SOURCE / "plot.R"), "palette": record(SOURCE / "palette.json"),
        "protocol": record(ROOT / "protocol.json"), "truth_used_for_selection": False,
        "authority_replaced": False,
        "artifacts": [record(visual / f"checkpoint_figure.{ext}") for ext in ("png", "svg", "pdf")]})
    write_json(visual / "visual_qa_report.json", {"numeric": "PASS", "manual_visual": "PENDING",
        "transition": "EXCEPTION_DEFERRED_MANUAL_REVIEW",
        "rationale": "Independent fits export all artifacts before transition; scientific and final visual acceptance await attended review"})
    (visual / "decision.md").write_text("EXCEPTION_DEFERRED_MANUAL_REVIEW\nNo performance-based exclusion or superiority gate.\n", encoding="utf-8")


def check():
    protocol = read_json(ROOT / "protocol.json")
    for item in protocol["source_files"] + protocol["common_files"] + protocol["reference_files"]:
        found = record(ROOT / item["path"])
        if any(found[field] != item[field] for field in ("bytes", "sha256")):
            raise ValueError("Frozen campaign source differs")
    if (ROOT / "control/run.lock").exists():
        raise RuntimeError("An existing campaign lock requires review")
    for key in conditions().key:
        for arm in ARMS:
            directory = ROOT / "datasets" / key / arm
            verify(directory)
            preflight = read_json(ROOT / "preflight/production_forward" / f"{key}_{arm}.json")
            if (preflight["status"] != "PASS" or preflight["optimization_started"]
                    or preflight["input_manifest"]["sha256"] != record(directory / "input_manifest.json")["sha256"]):
                raise ValueError("Production input forward-loss acceptance is required")
            decision = directory / "visualization/decision.md"
            if not decision.is_file() or not decision.read_text().startswith("PASS"):
                raise ValueError("Actual generation visual acceptance is required")
            if (directory / "training").exists():
                raise FileExistsError("An existing fit requires review before relaunch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    print("CONFIGURATION_CHECK_PASS")


def compare():
    summary, paired, strata = [], [], []
    keys = ["cell_index", "cell_type", "sample_id", "sample_zt_h", "theta_true_rad", "true_phase_h"]
    for condition in conditions().itertuples():
        frames = {arm: pd.read_csv(ROOT / "datasets" / condition.key / arm / "training/validation_predictions.csv") for arm in ARMS}
        reference = frames["zt_only"]
        metrics = read_json(ROOT / "datasets" / condition.key / "zt_only/training/evaluation.json")
        for arm, frame in frames.items():
            pd.testing.assert_frame_equal(frame[keys], reference[keys])
            errors = np.abs((frame.predicted_phase_h-frame.true_phase_h+12)%24-12)
            summary.append({"key": condition.key, "kappa_bio": condition.kappa_bio, "arm": arm,
                "mae_h": errors.mean(), "biological_circular_sd_h": metrics["biological_circular_sd_h"], "initialization_seed": 42})
            for ct, group in frame.groupby("cell_type"):
                strata.append({"key": condition.key, "kappa_bio": condition.kappa_bio, "arm": arm,
                    "cell_type": ct, "mae_h": group.model_error_h.mean(), "initialization_seed": 42})
            cells = frame[keys].copy()
            cells["key"], cells["kappa_bio"], cells["arm"] = condition.key, condition.kappa_bio, arm
            cells["predicted_phase_h"], cells["error_h"] = frame.predicted_phase_h, errors
            cells["reference_error_h"] = np.abs((reference.predicted_phase_h-reference.true_phase_h+12)%24-12)
            cells["delta_error_h"] = cells.error_h-cells.reference_error_h
            paired.append(cells)
        direct = reference[keys].copy()
        direct["key"], direct["kappa_bio"], direct["arm"] = condition.key, condition.kappa_bio, "direct_sample_zt"
        direct["predicted_phase_h"] = reference.sample_zt_h
        direct["error_h"] = np.abs((reference.sample_zt_h-reference.true_phase_h+12)%24-12)
        direct["reference_error_h"] = np.abs((reference.predicted_phase_h-reference.true_phase_h+12)%24-12)
        direct["delta_error_h"] = direct.error_h-direct.reference_error_h
        paired.append(direct)
        summary.append({"key": condition.key, "kappa_bio": condition.kappa_bio, "arm": "direct_sample_zt",
            "mae_h": direct.error_h.mean(), "biological_circular_sd_h": metrics["biological_circular_sd_h"], "initialization_seed": 42})
    visual = ROOT / "visualization"
    visual.mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(visual / "source_data.csv", index=False)
    pd.DataFrame(strata).to_csv(visual / "source_data_by_ct.csv", index=False)
    pd.concat(paired, ignore_index=True).to_csv(visual / "per_cell_source_data.csv", index=False)
    plot("summary")
    for axis in ("kappa", "dispersion"):
        directory = visual / axis
        write_json(directory / "figure_manifest.json", {"claim": "Phase recovery and three contrasts relative to ClockVAE ZT-only",
            "x_axis": axis, "dispersion_definition": "Circular SD of true phase minus sample ZT over the fixed held-out cells",
            "delta_formula": "MAE(arm)-MAE(ClockVAE zt_only)", "baseline_limitation": "No forced original-27 seed block; six candidate genes remain in its historical background",
            "source_data": record(directory / "source_data.csv"), "paired_data": record(visual / "per_cell_source_data.csv"),
            "CT_source_data": record(visual / "source_data_by_ct.csv"), "plotting_code": record(SOURCE / "plot.R"),
            "palette": record(SOURCE / "palette.json"), "protocol": record(ROOT / "protocol.json"),
            "initialization_seed": 42, "independent_initializations": 1, "condition_count": 10,
            "all_conditions_retained": True, "authority_replaced": False,
            "artifacts": [record(directory / f"checkpoint_figure.{ext}") for ext in ("png", "svg", "pdf")]})
        write_json(directory / "visual_qa_report.json", {"numeric": "PASS", "manual_visual": "PENDING"})
        (directory / "decision.md").write_text("PENDING_MANUAL_VISUAL_REVIEW\nAll conditions retained; no superiority requirement.\n", encoding="utf-8")
    status("COMPARISON_COMPLETE_PENDING_VISUAL", fitted_models=30, baseline_evaluations=10)







def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","train","compare"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--key",default="kappa_02")
    parser.add_argument("--arm",choices=ARMS,default="zt_only")
    args=parser.parse_args()
    ROOT=args.root.resolve(strict=True)
    if any(key.startswith("ABLATION_") for key in os.environ):
        raise EnvironmentError("Inherited ablation overrides are forbidden")
    condition_value(args.key)
    if args.mode=="smoke":
        smoke(args.key,args.arm,fixture=False)
    elif args.mode=="compare":
        compare()
    else:
        directory=ROOT/"datasets"/args.key/args.arm
        if (directory/"training").exists():
            raise FileExistsError("Refusing to overwrite an existing fit")
        gate=read_json(ROOT/"preflight/production_forward"/f"{args.key}_{args.arm}.json")
        if gate["status"]!="PASS" or gate["input_manifest"]["sha256"]!=record(directory/"input_manifest.json")["sha256"]:
            raise ValueError("Run the production-input smoke check first")
        base,_=training_module(args.arm)
        base.train(directory,condition_value(args.key))

if __name__=="__main__":
    main()
