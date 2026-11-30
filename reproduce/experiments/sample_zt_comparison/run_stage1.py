"""Train and evaluate the registered phase-dispersion experiment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch

from common import ROOT, record, write_json


def load_training():
    from matplotlib.figure import Figure
    if not getattr(Figure.savefig, "_dispersion_vector_exports", False):
        original_savefig = Figure.savefig

        def savefig(figure, destination, *args, **kwargs):
            result = original_savefig(figure, destination, *args, **kwargs)
            if isinstance(destination, (str, Path)) and Path(destination).suffix.lower() == ".png":
                vector_kwargs = {key: value for key, value in kwargs.items() if key not in ("format", "dpi")}
                for extension in (".pdf", ".svg"):
                    original_savefig(figure, Path(destination).with_suffix(extension), *args, **vector_kwargs)
            return result

        savefig._dispersion_vector_exports = True
        Figure.savefig = savefig
    from chronoregnet.clockvae import train, config
    config.SPECIES_CONFIG["mouse"] = dict(config.SPECIES_CONFIG["mouse"])
    config.SPECIES_CONFIG["mouse"].update(n_marker=0, n_hvg=2000, anchor_genes=[], peak_hours={})
    original_loader = train.load_synthetic_data_full
    original_config = train.get_train_config
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))

    def loader(path):
        dataset = original_loader(path)
        dataset.theta_true.fill_(-1)
        return dataset

    def get_config(species):
        result = original_config(species)
        for key, expected in protocol["loss_contract"].items():
            if getattr(result, key) != expected:
                raise ValueError(f"Default training parameter differs: {key}")
        result.preset_val_idx = str(ROOT / "common/val_idx.npy")
        return result

    def validate(dataset, count, names):
        if count != 0 or names:
            raise ValueError("The no-seed model has a nonempty seed block")
        if dataset.x_rna.shape[1] != 2000 or dataset.x_atac.shape[1] != 2000:
            raise ValueError("The no-seed feature dimensions differ")

    train.load_synthetic_data_full = loader
    train.get_train_config = get_config
    train.validate_anchor_nonzero = validate
    torch.set_num_threads(2)
    return train


def verify_input(directory: Path, fixture=False):
    meta = json.loads((directory / "input_manifest.json").read_text(encoding="utf-8-sig"))
    for entry in meta["files"]:
        path = directory / "input" / entry["file"]
        fingerprint = record(path)
        if fingerprint["bytes"] != entry["bytes"] or fingerprint["md5"] != entry["md5"]:
            raise ValueError(f"Transferred input differs: {path.name}")
    genes = (directory / "input/gene_names.txt").read_text(encoding="utf-8-sig").splitlines()
    excluded = set((ROOT / "common/excluded_seeds.txt").read_text(encoding="utf-8").splitlines())
    if len(genes) != 2000 or len(set(genes)) != 2000 or excluded.intersection(genes):
        raise ValueError("Seed exclusion or feature-axis integrity failed")
    if genes != (ROOT / "common/gene_names.txt").read_text(encoding="utf-8").splitlines():
        raise ValueError("Input gene axis differs between datasets")
    expected = 96 if fixture else 20000
    for name in ("x_rna", "x_atac", "x_rna_raw"):
        matrix = np.load(directory / f"input/{name}.npy", mmap_mode="r", allow_pickle=False)
        if matrix.shape != (expected, 2000) or not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError(f"Invalid input: {name}")
    if int(np.load(directory / "input/n_marker.npy")[0]) != 0:
        raise ValueError("A seed block remains in the data")
    if not fixture:
        cells = pd.read_csv(ROOT / "common/cells.csv")
        observed = pd.read_csv(directory / "cell_metadata.csv")
        for key in ("cell_index", "cell_type", "sample_id", "sample_zt_h"):
            if not np.array_equal(cells[key].to_numpy(), observed[key].to_numpy()):
                raise ValueError(f"Frozen sample identity differs: {key}")
        theta = np.load(directory / "input/theta_true.npy")
        if not np.allclose(theta, observed.theta_true_rad, atol=3e-7, rtol=0):
            raise ValueError("Phase export differs from recorded generation metadata")
    return meta


def smoke(directory):
    verify_input(directory, fixture=True)
    training = load_training()
    dataset = training.load_synthetic_data_full(str(directory / "input"))
    cfg = training.get_train_config("mouse")
    model = training.ClockVAE.from_train_config(training.get_model_config("mouse"), cfg, n_conditions=1)
    model.eval()
    batch = {key: torch.stack([dataset[i][key] for i in range(8)]) for key in dataset[0]}
    with torch.no_grad():
        result = model(batch["x_rna"], batch["x_atac"], batch["cell_type_id"], batch["condition_id"])
        loss, _ = training.compute_loss(
            x_rna_hat=result["x_rna_hat"], x_atac_hat=result["x_atac_hat"], theta_hat=result["theta_hat"],
            mu_rna=result["mu_rna"], mu_atac=result["mu_atac"], log_kappa_joint=result["log_kappa_joint"],
            x_rna_true=batch["x_rna"], x_atac_true=batch["x_atac"], sample_zt=batch["sample_zt"],
            cfg=cfg, kl_weight=.1, both_modalities=True, anchor_idx=None, peak_phases=None)
    if not torch.isfinite(loss) or not torch.isfinite(result["theta_hat"]).all():
        raise ValueError("The default model smoke test produced nonfinite values")
    output = {"status": "PASS", "device": "CPU forward/loss smoke only",
              "input_features": 2000, "seed_features": 0, "loss": float(loss),
              "truth_hidden": bool(torch.all(dataset.theta_true == -1)), "optimization_started": False}
    write_json(ROOT / "preflight/model_smoke.json", output)
    print(json.dumps(output, indent=2))


def error_hours(prediction, truth):
    return np.abs(np.angle(np.exp(1j * (prediction - truth)))) * 12 / np.pi


def render(directory, cells, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette = json.loads((Path(__file__).parent / "palette.json").read_text(encoding="utf-8"))
    visual = directory / "training/visualization"
    visual.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(directory / "training/training_history.csv")
    history.to_csv(visual / "training_source_data.csv", index=False)
    cells.to_csv(visual / "source_data.csv", index=False)
    with plt.rc_context({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), layout="constrained")
        epoch = history["epoch"] if "epoch" in history else np.arange(1, len(history) + 1)
        axes[0].plot(epoch, history.trn_loss, color=palette["palette"]["C5"], label="Training")
        axes[0].plot(epoch, history.val_loss, color=palette["palette"]["C1"], label="Validation")
        axes[0].axvline(31, color=palette["palette"]["gray_dark"], ls="--", lw=.8)
        axes[0].scatter([metrics["best_epoch"]], [metrics["selection_value"]], color="black", s=20, zorder=4)
        axes[0].set(xlabel="Epoch", ylabel="Total loss", title="Checkpoint selection")
        axes[0].legend(frameon=False)
        for ct, group in cells.groupby("cell_type"):
            axes[1].scatter(group.true_phase_h, group.predicted_phase_h, s=2, alpha=.3,
                            color=palette["cell_type"][ct], rasterized=True)
        axes[1].plot([0, 24], [0, 24], color=palette["palette"]["gray_dark"], ls="--", lw=.8)
        axes[1].set(xlabel="True phase (h)", ylabel="Predicted phase (h)",
                    xlim=(0, 24), ylim=(0, 24), title="Held-out cells")
        axes[2].bar([0, 1], [metrics["model_mae_h"], metrics["sample_zt_mae_h"]],
                    color=[palette["palette"]["C1"], palette["palette"]["gray_dark"]], width=.65)
        axes[2].set(xticks=[0, 1], xticklabels=["No seed + ZT", "Sample ZT"],
                    ylabel="Circular MAE (h)", title=f"Kappa = {metrics['kappa_bio']}")
        fig.savefig(visual / "checkpoint_figure.svg", facecolor="white")
        fig.savefig(visual / "checkpoint_figure.pdf", facecolor="white")
        fig.savefig(visual / "checkpoint_figure.png", dpi=300, facecolor="white")
        plt.close(fig)
    write_json(visual / "figure_manifest.json", {
        "claim": "Held-out phase-recovery performance without the 27 designated seed genes",
        "kappa_bio": metrics["kappa_bio"], "initialization_seed": 42,
        "checkpoint_selection": "post-warmup validation loss; no true-phase alignment",
        "source_data": record(visual / "source_data.csv"), "history": record(visual / "training_source_data.csv"),
        "code": record(Path(__file__)), "palette": record(Path(__file__).parent / "palette.json"),
        "n_initializations": 1, "uncertainty_displayed": False, "reference": "direct sample-ZT prediction"})
    write_json(visual / "visual_qa_report.json", {"numeric": "PASS", "manual_visual": "PENDING"})
    (visual / "decision.md").write_text("PENDING_MANUAL_VISUAL_REVIEW\nNo performance superiority gate is imposed.\n", encoding="utf-8")


def evaluate(directory, kappa):
    load_training()
    from chronoregnet.clockvae.inference.latent import load_model
    checkpoint = directory / "training/checkpoints/best_model.pt"
    model, _, device = load_model(str(checkpoint))
    inputs = directory / "input"
    rna, atac = (np.load(inputs / f"{name}.npy", mmap_mode="r") for name in ("x_rna", "x_atac"))
    ct = np.load(inputs / "ct_labels.npy")
    validation = np.load(ROOT / "common/val_idx.npy")
    prediction, posterior = [], []
    with torch.no_grad():
        for start in range(0, len(validation), 256):
            rows = validation[start:start+256]
            output = model.predict_full(torch.tensor(np.asarray(rna[rows]), device=device),
                                        torch.tensor(np.asarray(atac[rows]), device=device),
                                        torch.tensor(ct[rows], dtype=torch.long, device=device),
                                        torch.zeros(len(rows), dtype=torch.long, device=device))
            prediction.extend(output["theta_hat"].cpu().numpy().ravel())
            posterior.extend(output["kappa"].cpu().numpy().ravel())
    prediction, posterior = np.asarray(prediction), np.asarray(posterior)
    if not np.isfinite(prediction).all() or not np.isfinite(posterior).all():
        raise ValueError("Nonfinite model predictions")
    metadata = pd.read_csv(directory / "cell_metadata.csv").iloc[validation].copy()
    truth = metadata.theta_true_rad.to_numpy()
    zt_rad = metadata.sample_zt_h.to_numpy() * np.pi / 12
    model_error = error_hours(prediction, truth)
    baseline_error = error_hours(zt_rad, truth)
    resultant = np.abs(np.exp(1j * (truth - zt_rad)).mean())
    selected = json.loads((directory / "training/metrics.json").read_text(encoding="utf-8"))
    history = pd.read_csv(directory / "training/training_history.csv")
    eligible = history.loc[history.selection_eligible.astype(bool)]
    if (not len(eligible) or not np.isfinite(history.trn_loss).all() or not np.isfinite(eligible.val_loss).all()
            or selected["theta_true_used_for_selection"] or selected["best_epoch"] < 31):
        raise ValueError("Checkpoint or numerical acceptance failed")
    metrics = {"status": "COMPLETE_PENDING_MANUAL_VISUAL", "kappa_bio": kappa,
               "n_validation_cells": len(validation), "initialization_seed": 42,
               "model_mae_h": float(model_error.mean()), "sample_zt_mae_h": float(baseline_error.mean()),
               "delta_mae_h": float(model_error.mean() - baseline_error.mean()),
               "biological_circular_sd_h": float(np.sqrt(-2 * np.log(resultant)) * 12 / np.pi),
               "best_epoch": int(selected["best_epoch"]), "selection_value": selected["selection_value"],
               "true_phase_used_for_selection": False, "posthoc_phase_alignment": False,
               "checkpoint": record(checkpoint)}
    metadata["predicted_phase_h"] = prediction * 12 / np.pi % 24
    metadata["posterior_kappa"] = posterior
    metadata["model_error_h"] = model_error
    metadata["sample_zt_error_h"] = baseline_error
    metadata.to_csv(directory / "training/validation_predictions.csv", index=False)
    write_json(directory / "training/evaluation.json", metrics)
    if os.environ.get("STAGE1_PLOT_BACKEND") != "R":
        render(directory, metadata, metrics)
    print(json.dumps(metrics, indent=2))


def train(directory, kappa):
    verify_input(directory)
    if not (directory / "visualization/decision.md").read_text(encoding="utf-8-sig").startswith(("PASS", "EXCEPTION_DEFERRED_MANUAL_REVIEW")):
        raise ValueError("Generation visual acceptance is pending")
    training = load_training()
    if not torch.cuda.is_available():
        raise RuntimeError("The CUDA environment is unavailable")
    argv = sys.argv
    try:
        sys.argv = ["clockvae-train", "--data_dir", str(directory / "input"),
                    "--run_dir", str(directory / "training"), "--species", "mouse", "--seed", "42"]
        args = training.parse_args()
    finally:
        sys.argv = argv
    training.train(args)
    observed = np.load(directory / "training/val_idx.npy")
    if not np.array_equal(observed, np.load(ROOT / "common/val_idx.npy")):
        raise ValueError("The executed validation split differs")
    evaluate(directory, kappa)
