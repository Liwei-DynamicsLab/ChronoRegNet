"""Shared contracts for the v31 Stage1 phase-recovery benchmark.

Method runners may read ``method_input.npz`` and the frozen acrophase prior.
Only ``evaluate_predictions.py`` may read ``evaluation_truth.npz``.  Keeping
that boundary in code prevents a runner from using continuous synthetic phase
or sample ZT as an input feature.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = "stage1-benchmark-v31-1.0"
METHOD_INPUT_KEYS = {
    "row_id",
    "x_rna",
    "x_rna_raw",
    "x_atac",
    "cell_type_id",
    "condition_id",
}
TRUTH_KEYS = {
    "row_id",
    "theta_true",
    "t_true_h",
    "cell_type_id",
    "sample_zt",
}
FORBIDDEN_METHOD_KEYS = {
    "theta_true",
    "t_true_h",
    "sample_zt",
    "sample_id",
}
TAU = 2.0 * math.pi


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_new_directory(path: Path) -> Path:
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def load_gene_names(path: Path, expected_features: int) -> list[str]:
    genes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if len(genes) != expected_features:
        raise ValueError(
            f"Gene-name axis has {len(genes)} entries; expected {expected_features}"
        )
    if any(not gene for gene in genes) or len(set(genes)) != len(genes):
        raise ValueError("Gene-name axis contains empty or duplicate identifiers")
    return genes


def _require_vector(name: str, value: np.ndarray, n_cells: int) -> None:
    if value.ndim != 1 or len(value) != n_cells:
        raise ValueError(f"{name} must be a vector aligned to {n_cells} cells")


def validate_row_ids(values: np.ndarray) -> None:
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("row_id must be a nonempty vector with at least two cells")
    names = [str(value).strip() for value in values]
    if len(set(names)) != len(names) or any(value.lower() in ("", "nan", "none") for value in names):
        raise ValueError("row_id must be nonempty and globally unique")


def validate_integer_values(name: str, values: np.ndarray, maximum: int) -> None:
    if (values.dtype.kind not in "iuf" or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > maximum)
            or np.any(values != np.floor(values))):
        raise ValueError(f"{name} must contain finite non-negative integers <= {maximum}")


def registered_sha256(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError("A complete hexadecimal SHA-256 is required")
    return value.lower()


def verify_cohort_manifest(directory: Path) -> dict[str, Any]:
    manifest = json.loads((directory / "input_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("technical_status") != "PASS":
        raise ValueError("the source cohort input manifest is not technical PASS")
    for name in ("method_input.npz", "evaluation_truth.npz", "gene_names.txt"):
        expected = manifest.get("outputs", {}).get(name, {})
        if sha256_file(directory / name) != registered_sha256(expected.get("sha256")):
            raise ValueError(f"Registered cohort content changed: {name}")
    return manifest


def load_method_input(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        unexpected_truth = sorted(keys & FORBIDDEN_METHOD_KEYS)
        if unexpected_truth:
            raise ValueError(
                "Method input illegally contains evaluation-only fields: "
                + ", ".join(unexpected_truth)
            )
        missing = sorted(METHOD_INPUT_KEYS - keys)
        if missing:
            raise KeyError("Method input is missing: " + ", ".join(missing))
        if keys != METHOD_INPUT_KEYS:
            raise ValueError("Unregistered fields are not allowed in method input")
        data = {name: archive[name] for name in METHOD_INPUT_KEYS}
    validate_method_input(data)
    return data


def validate_method_input(data: dict[str, np.ndarray]) -> None:
    if data["x_rna"].ndim != 2 or min(data["x_rna"].shape) < 1 or len(data["x_rna"]) < 2:
        raise ValueError("x_rna must be a two-dimensional nonempty cell-by-feature matrix")
    n_cells = len(data["x_rna"])
    for key in ("x_rna_raw", "x_atac"):
        if data[key].shape != data["x_rna"].shape:
            raise ValueError(f"{key} is not aligned with x_rna")
    for key in ("row_id", "cell_type_id", "condition_id"):
        _require_vector(key, data[key], n_cells)
    validate_row_ids(data["row_id"])
    for key in ("cell_type_id", "condition_id"):
        validate_integer_values(key, data[key], np.iinfo(np.int16).max)
    if not np.isfinite(data["x_rna"]).all() or not np.isfinite(data["x_atac"]).all():
        raise ValueError("Method input contains non-finite log-scale values")
    if np.any(data["x_rna"] < 0) or np.any(data["x_atac"] < 0):
        raise ValueError("Method input log-scale matrices must be non-negative")
    validate_integer_values("x_rna_raw", data["x_rna_raw"], np.iinfo(np.int32).max)


def load_truth(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        missing = sorted(TRUTH_KEYS - keys)
        if missing:
            raise KeyError("Evaluation truth is missing: " + ", ".join(missing))
        data = {name: archive[name] for name in TRUTH_KEYS}
    validate_truth(data)
    return data


def validate_truth(data: dict[str, np.ndarray]) -> None:
    validate_row_ids(data["row_id"])
    n_cells = len(data["row_id"])
    for key in TRUTH_KEYS:
        _require_vector(key, data[key], n_cells)
    if not np.isfinite(data["theta_true"]).all() or not np.isfinite(data["t_true_h"]).all():
        raise ValueError("Evaluation truth contains non-finite phase values")
    if np.min(data["theta_true"]) < 0 or np.max(data["theta_true"]) > TAU + 1e-5:
        raise ValueError("theta_true must lie in [0, 2*pi]")
    if np.any(data["t_true_h"] < 0) or np.any(data["t_true_h"] > 24 + 1e-5):
        raise ValueError("t_true_h must lie in [0, 24]")
    if np.max(circular_distance_hours(data["theta_true"], data["t_true_h"] / 24 * TAU)) > 1e-4:
        raise ValueError("Truth radians and hours are inconsistent")
    validate_integer_values("cell_type_id", data["cell_type_id"], np.iinfo(np.int16).max)
    if not np.isin(data["sample_zt"], (0, 4, 8, 12, 16, 20)).all():
        raise ValueError("sample_zt must use the six prespecified ZT groups")


def load_acrophase_prior(path: Path) -> list[dict[str, float | str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"gene", "acrophase_rad", "weight"}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(f"Prior must contain tab-separated columns {sorted(required)}")
        rows: list[dict[str, float | str]] = []
        for row in reader:
            gene = (row["gene"] or "").strip()
            phase = float(row["acrophase_rad"])
            weight = float(row["weight"])
            if not gene or not math.isfinite(phase) or not math.isfinite(weight) or weight <= 0:
                raise ValueError("Acrophase prior contains an invalid row")
            rows.append({"gene": gene, "acrophase_rad": phase % TAU, "weight": weight})
    if len(rows) < 3 or len({str(row["gene"]) for row in rows}) != len(rows):
        raise ValueError("Acrophase prior requires at least three unique genes")
    return rows


def circular_distance_rad(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    delta = np.abs((np.asarray(left) - np.asarray(right)) % TAU)
    return np.minimum(delta, TAU - delta)


def circular_distance_hours(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return circular_distance_rad(left, right) / TAU * 24.0


def phase_hours(phase_rad: np.ndarray) -> np.ndarray:
    return np.asarray(phase_rad, dtype=np.float64) % TAU / TAU * 24.0


def align_with_acrophase_prior(
    raw_phase_rad: np.ndarray,
    x_rna: np.ndarray,
    gene_names: Iterable[str],
    prior_rows: list[dict[str, float | str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resolve circular rotation/reflection without looking at synthetic GT.

    A cosinor is fitted to each frozen prior gene as a function of a method's
    raw phase.  The fixed biological acrophase table then determines the
    global direction and shift.  This is valid for CYCLOPS and Cyclum, whose
    circular coordinate has otherwise arbitrary orientation.
    """
    phase = np.asarray(raw_phase_rad, dtype=np.float64).reshape(-1) % TAU
    if x_rna.shape[0] != len(phase):
        raise ValueError("RNA and raw phase axes are not aligned")
    names = list(gene_names)
    lookup = {name: index for index, name in enumerate(names)}
    design = np.column_stack((np.ones(len(phase)), np.sin(phase), np.cos(phase)))
    observed: list[tuple[str, float, float, float]] = []
    for row in prior_rows:
        gene = str(row["gene"])
        if gene not in lookup:
            continue
        response = np.asarray(x_rna[:, lookup[gene]], dtype=np.float64)
        if np.std(response) <= 1e-10:
            continue
        coefficient, *_ = np.linalg.lstsq(design, response, rcond=None)
        amplitude = float(np.hypot(coefficient[1], coefficient[2]))
        if amplitude <= 1e-10:
            continue
        observed.append(
            (
                gene,
                float(math.atan2(coefficient[1], coefficient[2]) % TAU),
                float(row["acrophase_rad"]),
                float(row["weight"]),
            )
        )
    if len(observed) < 3:
        raise RuntimeError(
            "Fewer than three informative frozen-prior genes are available for orientation"
        )

    candidates: list[dict[str, Any]] = []
    for direction in (1, -1):
        shifts = np.asarray(
            [
                target - observed_phase if direction == 1 else target + observed_phase
                for _, observed_phase, target, _ in observed
            ],
            dtype=np.float64,
        )
        weights = np.asarray([weight for *_, weight in observed], dtype=np.float64)
        shift = math.atan2(
            float(np.sum(weights * np.sin(shifts))),
            float(np.sum(weights * np.cos(shifts))),
        ) % TAU
        aligned_gene_phase = np.asarray(
            [
                (observed_phase + shift) % TAU
                if direction == 1
                else (shift - observed_phase) % TAU
                for _, observed_phase, _, _ in observed
            ]
        )
        target_phase = np.asarray([target for _, _, target, _ in observed])
        error = circular_distance_rad(aligned_gene_phase, target_phase)
        candidates.append(
            {
                "direction": direction,
                "shift_rad": float(shift),
                "weighted_rmse_rad": float(np.sqrt(np.average(error**2, weights=weights))),
                "gene_error_rad": error.tolist(),
            }
        )
    selected = min(candidates, key=lambda item: float(item["weighted_rmse_rad"]))
    aligned = (int(selected["direction"]) * phase + float(selected["shift_rad"])) % TAU
    return aligned, {
        "orientation_rule": "frozen_acrophase_prior_cosinor",
        "truth_used": False,
        "n_informative_prior_genes": len(observed),
        "genes": [gene for gene, *_ in observed],
        "candidates": candidates,
        "selected": selected,
    }


def write_predictions(
    path: Path,
    row_ids: np.ndarray,
    phase_rad: np.ndarray,
    kappa: np.ndarray | None = None,
) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite predictions: {path}")
    phases = np.asarray(phase_rad, dtype=np.float64).reshape(-1) % TAU
    validate_row_ids(np.asarray(row_ids))
    if len(row_ids) != len(phases) or not np.isfinite(phases).all():
        raise ValueError("Prediction phases are non-finite or not row-aligned")
    if kappa is not None:
        kappa = np.asarray(kappa, dtype=np.float64).reshape(-1)
        if len(kappa) != len(phases) or not np.isfinite(kappa).all() or np.any(kappa < 0):
            raise ValueError("kappa is invalid or not row-aligned")
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["row_id", "pred_phase_rad", "pred_h"]
        if kappa is not None:
            fieldnames.append("kappa")
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row_id in enumerate(row_ids):
            row = {
                "row_id": str(row_id),
                "pred_phase_rad": f"{phases[index]:.10f}",
                "pred_h": f"{phase_hours(phases[index]):.10f}",
            }
            if kappa is not None:
                row["kappa"] = f"{kappa[index]:.10f}"
            writer.writerow(row)


def read_predictions(path: Path, expected_row_ids: np.ndarray) -> dict[str, np.ndarray]:
    validate_row_ids(np.asarray(expected_row_ids))
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"row_id", "pred_phase_rad"}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError("Prediction CSV requires row_id and pred_phase_rad")
        rows = list(reader)
    if len(rows) != len(expected_row_ids):
        raise ValueError("Prediction row count differs from evaluation truth")
    by_id = {str(row["row_id"]): row for row in rows}
    expected = [str(value) for value in expected_row_ids]
    if len(by_id) != len(rows) or set(by_id) != set(expected):
        raise ValueError("Prediction row_id set is not exactly aligned with truth")
    phase = np.asarray([float(by_id[row_id]["pred_phase_rad"]) % TAU for row_id in expected])
    if not np.isfinite(phase).all():
        raise ValueError("Prediction contains non-finite phases")
    if "pred_h" in (reader.fieldnames or []):
        hours = np.asarray([float(by_id[row_id]["pred_h"]) for row_id in expected])
        if (not np.isfinite(hours).all() or np.any(hours < 0) or np.any(hours > 24)
                or np.max(circular_distance_hours(phase, hours / 24 * TAU)) > 1e-4):
            raise ValueError("Prediction radians and hours are inconsistent")
    result = {"row_id": np.asarray(expected), "pred_phase_rad": phase}
    if "kappa" in (reader.fieldnames or []):
        kappa = np.asarray([float(by_id[row_id]["kappa"]) for row_id in expected])
        if not np.isfinite(kappa).all() or np.any(kappa < 0):
            raise ValueError("Prediction contains invalid kappa")
        result["kappa"] = kappa
    return result
