"""Check the manuscript's nine original-panel fits without training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .zt_calibration import apply_calibration, circular_error_h, fit_calibration
else:
    from zt_calibration import apply_calibration, circular_error_h, fit_calibration


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT.parents[1] / "figures/source_data/modality_ablation"
PROTOCOL = json.loads((ROOT / "manuscript_protocol.json").read_text(encoding="utf-8"))


def validate_table(table):
    expected = {(arm, seed) for arm in PROTOCOL["arms"] for seed in PROTOCOL["initializations"]}
    if len(table) != len(expected) or set(zip(table.arm, table.seed)) != expected:
        raise ValueError("Expected each of three initializations exactly once in each arm")
    if not (table.feature_panel == PROTOCOL["feature_panel"]).all():
        raise ValueError("Wrong feature panel")
    for key in ("n_train", "n_validation"):
        if not (table[key] == PROTOCOL[key]).all():
            raise ValueError(f"Unexpected {key}")
    rates = {arm: cfg["atac_encoder_omission_probability"] for arm, cfg in PROTOCOL["arms"].items()}
    if not (table.atac_encoder_omission_probability == table.arm.map(rates)).all():
        raise ValueError("Check the shared RNA baseline and multimodal omission rates")
    if not table.sign.isin([-1, 1]).all() or not table.shift_rad.between(-np.pi, np.pi).all():
        raise ValueError("Invalid calibration")
    for metric in ("raw_mae_h", "calibrated_mae_h"):
        if not table[metric].between(0, 12).all():
            raise ValueError(f"Invalid {metric}")
    if not table.checkpoint_sha256.str.fullmatch("[0-9a-f]{64}", na=False).all() or not table.checkpoint_sha256.is_unique:
        raise ValueError("Expected nine distinct checkpoint identities")
    raw = pd.read_csv(SOURCES / "manuscript_source_data.csv")
    comparison = raw[raw.atac_encoder_omission_probability == PROTOCOL["source_selection"]["comparison_dropout"]]
    joined = table.merge(comparison, on=["arm", "seed"], validate="one_to_one")
    if len(joined) != len(expected) or not np.allclose(joined.raw_mae_h, joined.mae_h, atol=1e-6, rtol=0):
        raise ValueError("Raw scores differ from the historical comparison")


def summarize(table):
    errors = table.groupby("arm").calibrated_mae_h
    return pd.DataFrame({"mean_h": errors.mean(), "sample_sd_h": errors.std(ddof=1)})


def verify_predictions(table, directory):
    """Recompute all metrics from optional archived predictions, never the saved errors."""
    inputs = ROOT / "inputs"
    for name, digest in PROTOCOL["registered_input_sha256"].items():
        if hashlib.sha256((inputs / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input {name}")
    train = np.load(inputs / "train_idx.npy")
    valid = np.load(inputs / "val_idx.npy")
    zt = np.load(inputs / "sample_zt.npy")[np.load(inputs / "sample_ids.npy")[train]]
    truth = np.load(inputs / "theta_true.npy")[valid]
    for row in table.itertuples():
        rate = row.atac_encoder_omission_probability
        run = directory / f"dropout_{rate:g}" / row.arm / f"seed_{row.seed:04d}"
        training = pd.read_csv(run / "training_calibration_predictions.csv")
        validation = pd.read_csv(run / "validation_predictions.csv")
        if not (np.array_equal(training.cell_index, train) and np.array_equal(validation.cell_index, valid)
                and np.array_equal(training.sample_zt_h, zt)):
            raise ValueError(f"Incorrect split order or training labels for {row.arm}, seed {row.seed}")
        params = fit_calibration(training.theta_pred, zt)
        pred = validation.theta_pred.to_numpy()
        raw = circular_error_h(pred, truth).mean()
        calibrated = circular_error_h(apply_calibration(pred, params), truth).mean()
        recorded = [row.sign, row.shift_rad, row.raw_mae_h, row.calibrated_mae_h]
        rescored = [params["sign"], params["shift_rad"], raw, calibrated]
        if not np.allclose(rescored, recorded, atol=1e-6, rtol=0):
            raise ValueError(f"Calibration or MAE mismatch for {row.arm}, seed {row.seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Optional root of original-panel prediction exports")
    args = parser.parse_args()
    table = pd.read_csv(SOURCES / "calibrated_27.csv")
    validate_table(table)
    if args.predictions:
        verify_predictions(table, args.predictions)
        print("Recomputed training-ZT calibration and validation errors for nine fits.")
    summary = summarize(table)
    means = summary.mean_h
    for arm in PROTOCOL["arms"]:
        print(f"{arm}  {means[arm]:.3f} +/- {summary.sample_sd_h[arm]:.3f} h (mean +/- sample SD)")
    for baseline in ("rna_only", "rna_atac_concat"):
        reduction = 1 - means["rna_atac_poe"] / means[baseline]
        print(f"PoE reduction relative to {baseline}  {reduction:.1%}")


if __name__ == "__main__":
    main()
