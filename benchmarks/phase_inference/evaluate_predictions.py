"""Evaluate a standardized Stage1 phase prediction without exposing truth to a runner."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from benchmark_core import (
    SCHEMA_VERSION,
    TAU,
    circular_distance_hours,
    load_truth,
    phase_hours,
    read_predictions,
    require_new_directory,
    sha256_file,
    write_json,
)


def circular_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    """Jammalamadaka-Sarma circular correlation, undefined for zero variation."""
    if min(abs(np.mean(np.exp(1j * left))), abs(np.mean(np.exp(1j * right)))) < 1e-12:
        return None
    left_center = math.atan2(float(np.mean(np.sin(left))), float(np.mean(np.cos(left))))
    right_center = math.atan2(float(np.mean(np.sin(right))), float(np.mean(np.cos(right))))
    left_sin = np.sin(left - left_center)
    right_sin = np.sin(right - right_center)
    denominator = float(np.sqrt(np.sum(left_sin**2) * np.sum(right_sin**2)))
    return float(np.sum(left_sin * right_sin) / denominator) if denominator > 1e-12 else None


def metric_row(true_phase: np.ndarray, predicted_phase: np.ndarray) -> dict[str, float | int | None]:
    errors_h = circular_distance_hours(true_phase, predicted_phase)
    return {
        "n_cells": int(len(errors_h)),
        "circular_mae_h": float(np.mean(errors_h)),
        "circular_rmse_h": float(np.sqrt(np.mean(errors_h**2))),
        "circular_medae_h": float(np.median(errors_h)),
        "circular_correlation": circular_correlation(true_phase, predicted_phase),
    }


def phase_coverage_entropy(phase_rad: np.ndarray, bins: int = 24) -> float:
    counts, _ = np.histogram(phase_rad % TAU, bins=bins, range=(0.0, TAU))
    probability = counts[counts > 0] / counts.sum()
    return float(-np.sum(probability * np.log(probability)) / np.log(bins))


def stratified_bootstrap_mae(
    true_phase: np.ndarray,
    predicted_phase: np.ndarray,
    cell_type_id: np.ndarray,
    sample_zt: np.ndarray,
    seed: int,
    n_bootstrap: int,
) -> dict[str, float | int]:
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 2:
        raise ValueError("n_bootstrap must be an integer >= 2")
    rng = np.random.default_rng(seed)
    errors_h = circular_distance_hours(true_phase, predicted_phase)
    strata = [
        np.flatnonzero((cell_type_id == ct) & (sample_zt == zt))
        for ct in np.unique(cell_type_id)
        for zt in np.unique(sample_zt)
    ]
    if any(len(indices) == 0 for indices in strata):
        raise ValueError("At least one CT-by-ZT stratum is empty")
    values = np.empty(n_bootstrap, dtype=np.float64)
    for draw in range(n_bootstrap):
        sampled = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in strata]
        )
        values[draw] = float(np.mean(errors_h[sampled]))
    return {
        "bootstrap_seed": seed,
        "bootstrap_draws": n_bootstrap,
        "circular_mae_h_ci_low": float(np.quantile(values, 0.025)),
        "circular_mae_h_ci_high": float(np.quantile(values, 0.975)),
    }


def evaluate(
    truth_path: Path,
    prediction_path: Path,
    method: str,
    output: Path,
    n_bootstrap: int = 1_000,
    seed: int = 2026,
) -> Path:
    if not method.strip():
        raise ValueError("method must be nonempty")
    truth_path = truth_path.resolve(strict=True)
    prediction_path = prediction_path.resolve(strict=True)
    truth = load_truth(truth_path)
    prediction = read_predictions(prediction_path, truth["row_id"])

    primary = metric_row(truth["theta_true"], prediction["pred_phase_rad"])
    primary["phase_coverage_entropy_24bin"] = phase_coverage_entropy(
        prediction["pred_phase_rad"]
    )
    primary.update(
        stratified_bootstrap_mae(
            truth["theta_true"],
            prediction["pred_phase_rad"],
            truth["cell_type_id"],
            truth["sample_zt"],
            seed=seed,
            n_bootstrap=n_bootstrap,
        )
    )
    output = require_new_directory(output)

    rows: list[dict[str, float | int | str | None]] = []
    for ct in sorted(np.unique(truth["cell_type_id"]).tolist()):
        for zt in sorted(np.unique(truth["sample_zt"]).tolist()):
            index = np.flatnonzero(
                (truth["cell_type_id"] == ct) & (truth["sample_zt"] == zt)
            )
            metrics = metric_row(truth["theta_true"][index], prediction["pred_phase_rad"][index])
            rows.append({"group": "cell_type_by_zt", "cell_type_id": int(ct), "sample_zt": int(zt), **metrics})
    for ct in sorted(np.unique(truth["cell_type_id"]).tolist()):
        index = np.flatnonzero(truth["cell_type_id"] == ct)
        rows.append(
            {"group": "cell_type", "cell_type_id": int(ct), "sample_zt": "", **metric_row(truth["theta_true"][index], prediction["pred_phase_rad"][index])}
        )
    for zt in sorted(np.unique(truth["sample_zt"]).tolist()):
        index = np.flatnonzero(truth["sample_zt"] == zt)
        rows.append(
            {"group": "sample_zt", "cell_type_id": "", "sample_zt": int(zt), **metric_row(truth["theta_true"][index], prediction["pred_phase_rad"][index])}
        )

    source_data = output / "source_data.csv"
    with source_data.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "row_id", "cell_type_id", "sample_zt", "true_phase_rad", "true_h",
                "pred_phase_rad", "pred_h", "circular_error_h", "kappa",
            ],
        )
        writer.writeheader()
        error_h = circular_distance_hours(truth["theta_true"], prediction["pred_phase_rad"])
        for index, row_id in enumerate(truth["row_id"]):
            writer.writerow(
                {
                    "row_id": str(row_id),
                    "cell_type_id": int(truth["cell_type_id"][index]),
                    "sample_zt": int(truth["sample_zt"][index]),
                    "true_phase_rad": f"{truth['theta_true'][index]:.10f}",
                    "true_h": f"{truth['t_true_h'][index]:.10f}",
                    "pred_phase_rad": f"{prediction['pred_phase_rad'][index]:.10f}",
                    "pred_h": f"{phase_hours(prediction['pred_phase_rad'][index]):.10f}",
                    "circular_error_h": f"{error_h[index]:.10f}",
                    "kappa": "" if "kappa" not in prediction else f"{prediction['kappa'][index]:.10f}",
                }
            )
    metrics_path = output / "metrics_by_group.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["group", "cell_type_id", "sample_zt", "n_cells", "circular_mae_h", "circular_rmse_h", "circular_medae_h", "circular_correlation"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    write_json(output / "metrics.json", {"method": method, "primary": primary})
    write_json(
        output / "evaluation_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "technical_status": "PASS",
            "method": method,
            "truth_used_only_by": "evaluate_predictions.py",
            "truth": {"path": str(truth_path), "sha256": sha256_file(truth_path)},
            "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
            "outputs": {
                "metrics.json": {"sha256": sha256_file(output / "metrics.json")},
                "metrics_by_group.csv": {"sha256": sha256_file(metrics_path)},
                "source_data.csv": {"sha256": sha256_file(source_data)},
            },
            "bootstrap": {"draws": n_bootstrap, "seed": seed, "strata": "cell_type_id x sample_zt"},
        },
    )
    (output / "decision.md").write_text(
        "# Stage1 benchmark evaluation\n\n"
        "Technical status: PASS. This directory records a method-specific development-cohort evaluation; "
        "it is not by itself evidence of independent external generalization.\n",
        encoding="utf-8",
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-bootstrap", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(args.truth, args.prediction, args.method, args.output, args.n_bootstrap, args.seed)


if __name__ == "__main__":
    main()
