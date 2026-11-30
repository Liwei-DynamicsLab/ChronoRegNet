from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

TAU = 2.0 * math.pi
FORBIDDEN_INPUT_FIELDS = {"theta_true", "true_hour", "sample_zt", "sample_id"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def require_new_directory(path: Path) -> Path:
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {path}")
    path.mkdir(parents=True)
    return path


def load_method_input(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        fields = set(archive.files)
        forbidden = sorted(fields & FORBIDDEN_INPUT_FIELDS)
        if forbidden:
            raise ValueError(f"Method input contains forbidden truth fields: {forbidden}")
        required = {"row_id", "x_rna", "x_rna_raw"}
        missing = sorted(required - fields)
        if missing:
            raise ValueError(f"Method input is missing fields: {missing}")
        data = {name: np.asarray(archive[name]) for name in required}
    row_id = data["row_id"].astype(str).reshape(-1)
    x_rna = np.asarray(data["x_rna"], dtype=np.float32)
    x_rna_raw = np.asarray(data["x_rna_raw"])
    if x_rna.ndim != 2 or x_rna_raw.shape != x_rna.shape or len(row_id) != x_rna.shape[0]:
        raise ValueError("Method input arrays are not row aligned")
    if len(set(row_id)) != len(row_id):
        raise ValueError("row_id values must be unique")
    if not np.isfinite(x_rna).all() or not np.isfinite(x_rna_raw).all():
        raise ValueError("Method input contains non-finite values")
    if np.any(x_rna < 0) or np.any(x_rna_raw < 0):
        raise ValueError("Stage1 method inputs must be non-negative")
    if not np.allclose(x_rna_raw, np.rint(x_rna_raw), atol=0.0, rtol=0.0):
        raise ValueError("x_rna_raw must contain integer counts")
    return {"row_id": row_id, "x_rna": x_rna, "x_rna_raw": x_rna_raw.astype(np.int64)}


def load_gene_names(path: Path, expected: int) -> list[str]:
    genes = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(genes) != expected or len(set(genes)) != len(genes):
        raise ValueError("Gene-name axis is missing, duplicated, or not feature aligned")
    return genes


def load_tempo_liver_prior(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"gene", "prior_acrophase_loc", "prior_acrophase_95_interval"}
    if not rows or not required <= set(rows[0]):
        raise ValueError("Tempo liver prior has an invalid schema")
    result = []
    for row in rows:
        gene = row["gene"].strip()
        phase = float(row["prior_acrophase_loc"]) % TAU
        interval = float(row["prior_acrophase_95_interval"])
        if not gene or not math.isfinite(phase) or not (0 < interval <= math.pi):
            raise ValueError("Tempo liver prior contains an invalid row")
        result.append({"gene": gene, "phase_rad": phase, "interval_rad": interval})
    if len({row["gene"] for row in result}) != len(result):
        raise ValueError("Tempo liver prior contains duplicate genes")
    return result


def load_cyclops_liver_seed_genes(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"gene_symbol_mouse", "phase_livr"}
    if not rows or not required <= set(rows[0]):
        raise ValueError("CYCLOPS seed table has an invalid schema")
    genes = [
        row["gene_symbol_mouse"].strip()
        for row in rows
        if row["gene_symbol_mouse"].strip()
        and row["phase_livr"].strip().upper() not in {"", "NULL", "NA"}
    ]
    return list(dict.fromkeys(genes))


def load_cyclops_alignment_prior(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"gene", "phase_rad"}
    if not rows or not required <= set(rows[0]):
        raise ValueError("CYCLOPS alignment prior has an invalid schema")
    result = []
    for row in rows:
        gene = row["gene"].strip()
        phase = float(row["phase_rad"])
        if not gene or not math.isfinite(phase):
            raise ValueError("CYCLOPS alignment prior contains an invalid row")
        result.append({"gene": gene, "phase_rad": phase % TAU})
    if len(result) != 17 or len({row["gene"] for row in result}) != 17:
        raise ValueError("CYCLOPS alignment prior must contain 17 unique genes")
    return result


def corrected_cosinor(expression: np.ndarray, phase_rad: np.ndarray, n_shifts: int = 20) -> tuple[float, float]:
    response = np.asarray(expression, dtype=np.float64).reshape(-1)
    phase = np.asarray(phase_rad, dtype=np.float64).reshape(-1) % TAU
    if len(response) != len(phase) or len(response) <= 5:
        raise ValueError("Corrected cosinor requires more than five aligned observations")
    shifts = np.linspace(TAU / n_shifts, TAU, n_shifts)
    best_shifted = None
    best_sse = math.inf
    for shift in shifts:
        shifted = (phase + shift) % TAU
        design = np.column_stack((np.ones(len(shifted)), shifted))
        coefficient, *_ = np.linalg.lstsq(design, response, rcond=None)
        residual = response - design @ coefficient
        sse = float(residual @ residual)
        if sse < best_sse:
            best_sse = sse
            best_shifted = shifted
    assert best_shifted is not None
    full = np.column_stack((
        np.ones(len(best_shifted)),
        best_shifted,
        np.sin(best_shifted),
        np.cos(best_shifted),
    ))
    coefficient, *_ = np.linalg.lstsq(full, response, rcond=None)
    residual = response - full @ coefficient
    full_sse = float(residual @ residual)
    if full_sse <= np.finfo(np.float64).eps:
        p_value = 0.0
    else:
        statistic = max(0.0, ((best_sse - full_sse) / 2.0) / (full_sse / (len(response) - 5)))
        denominator_df = len(response) - 5
        p_value = float((denominator_df / (denominator_df + 2.0 * statistic)) ** (denominator_df / 2.0))
    cosinor = np.column_stack((np.ones(len(phase)), np.sin(phase), np.cos(phase)))
    coefficient, *_ = np.linalg.lstsq(cosinor, response, rcond=None)
    acrophase = float(math.atan2(coefficient[1], coefficient[2]) % TAU)
    return p_value, acrophase


def align_with_cyclops_official_prior(
    raw_phase_rad: np.ndarray,
    x_rna: np.ndarray,
    gene_names: Iterable[str],
    prior_rows: list[dict[str, float]],
    p_cutoff: float = 0.05,
    shift_points: int = 192,
) -> tuple[np.ndarray, dict[str, Any]]:
    phase = np.asarray(raw_phase_rad, dtype=np.float64).reshape(-1) % TAU
    if x_rna.shape[0] != len(phase) or not np.isfinite(phase).all():
        raise ValueError("Raw phases are invalid or not row aligned")
    lookup = {gene: index for index, gene in enumerate(gene_names)}
    fits = []
    for row in prior_rows:
        gene = str(row["gene"])
        if gene not in lookup:
            continue
        response = np.asarray(x_rna[:, lookup[gene]], dtype=np.float64)
        if np.std(response) <= 1e-10:
            continue
        p_value, acrophase = corrected_cosinor(response, phase)
        fits.append({
            "gene": gene,
            "p_value": p_value,
            "predicted_acrophase_rad": acrophase,
            "reference_acrophase_rad": float(row["phase_rad"]),
        })
    retained = [row for row in fits if row["p_value"] < p_cutoff]
    if len(retained) < 3:
        raise RuntimeError("Fewer than three official CYCLOPS clock genes passed the alignment cutoff")
    shifts = np.linspace(-math.pi, math.pi, shift_points)
    candidates = []
    predicted = np.asarray([row["predicted_acrophase_rad"] for row in retained])
    reference = np.asarray([row["reference_acrophase_rad"] for row in retained])
    for direction in (1, -1):
        for shift in shifts:
            fitted = (direction * (predicted + shift)) % TAU
            score = float(np.mean((1.0 - np.cos(fitted - reference)) / 2.0))
            candidates.append({"direction": direction, "shift_rad": float(shift), "score": score})
    selected = min(candidates, key=lambda item: item["score"])
    aligned = (selected["direction"] * (phase + selected["shift_rad"])) % TAU
    return aligned, {
        "rule": "official_cyclops_17_gene_corrected_cosinor_alignment",
        "fit_truth_used": False,
        "evaluation_truth_used": False,
        "p_cutoff": p_cutoff,
        "shift_points": shift_points,
        "genes_tested": fits,
        "genes_retained": [row["gene"] for row in retained],
        "selected": selected,
    }


def write_phase_table(path: Path, row_ids: np.ndarray, phase_rad: np.ndarray, column: str = "pred_phase_rad") -> None:
    values = np.asarray(phase_rad, dtype=np.float64).reshape(-1) % TAU
    if len(values) != len(row_ids) or not np.isfinite(values).all():
        raise ValueError("Phase values are invalid or not row aligned")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_id", column, "pred_h"])
        writer.writeheader()
        for row_id, phase in zip(row_ids.astype(str), values):
            writer.writerow({"row_id": row_id, column: f"{phase:.10f}", "pred_h": f"{phase / TAU * 24.0:.10f}"})
