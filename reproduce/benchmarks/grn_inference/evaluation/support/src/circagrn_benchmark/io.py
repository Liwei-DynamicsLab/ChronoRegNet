from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class TruthEdge:
    source: str
    target: str
    is_true: bool
    is_dynamic: bool
    is_candidate: bool
    is_primary: bool
    is_peak_eligible: bool
    beta0: float
    beta_cos: float
    beta_sin: float

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)


@dataclass(frozen=True)
class PredictionEdge:
    source: str
    target: str
    topology_score: float
    static_weight: float | None
    beta0: float | None
    beta_cos: float | None
    beta_sin: float | None

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _field(row: dict[str, str], *names: str) -> str | None:
    for name in names:
        value = row.get(name)
        if value is not None and value.strip() != "":
            return value.strip()
    return None


def _boolean(value: str | None, *, default: bool | None = None) -> bool:
    if value is None:
        if default is None:
            raise ContractError("required boolean value is missing")
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y"}:
        return True
    if normalized in {"0", "false", "f", "no", "n"}:
        return False
    raise ContractError(f"invalid boolean value: {value!r}")


def _number(value: str | None, *, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise ContractError("required numeric value is missing")
        return default
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"numeric value must be finite: {value!r}")
    return result


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ContractError(f"CSV has no header: {path}")
        return list(reader)


def _matches(
    row: dict[str, str], *, cell_type: str, scenario: str | None, seed: str | None
) -> bool:
    row_cell_type = _field(row, "cell_type")
    if row_cell_type is None:
        raise ContractError("universe row lacks requested cell_type")
    if row_cell_type is not None and row_cell_type != cell_type:
        return False
    row_scenario = _field(row, "scenario")
    if scenario is not None and row_scenario is None:
        raise ContractError("universe row lacks requested scenario")
    if scenario is not None and row_scenario is not None and row_scenario != scenario:
        return False
    row_seed = _field(row, "seed")
    if seed is not None and row_seed is None:
        raise ContractError("universe row lacks requested seed")
    if seed is not None and row_seed is not None and row_seed != seed:
        return False
    return True


def read_universe(
    path: Path, *, cell_type: str, scenario: str | None = None, seed: str | None = None
) -> dict[tuple[str, str], TruthEdge]:
    output: dict[tuple[str, str], TruthEdge] = {}
    for row in _rows(path):
        if not _matches(row, cell_type=cell_type, scenario=scenario, seed=seed):
            continue
        source = _field(row, "regulator", "source", "tf")
        target = _field(row, "target", "gene")
        if source is None or target is None:
            raise ContractError("universe requires regulator/source and target columns")
        is_true = _boolean(_field(row, "is_true_edge"))
        beta0 = _number(_field(row, "beta0_gt", "beta0"), default=0.0)
        beta_cos = _number(_field(row, "beta_cos_gt", "beta_cos"), default=0.0)
        beta_sin = _number(_field(row, "beta_sin_gt", "beta_sin"), default=0.0)
        if not is_true and any(abs(value) > 1e-12 for value in (beta0, beta_cos, beta_sin)):
            raise ContractError(f"negative edge has non-zero GT coefficients: {source}->{target}")
        is_dynamic = _boolean(
            _field(row, "is_dynamic_gt"),
            default=is_true and math.hypot(beta_cos, beta_sin) > 1e-12,
        )
        is_candidate = _boolean(_field(row, "is_candidate"), default=True)
        is_primary = _boolean(
            _field(row, "is_primary_evaluation_universe"),
            default=source != target,
        )
        peak_field = _field(
            row,
            "is_peak_phase_evaluable_gt",
            "is_peak_phase_eligible_gt",
            "peak_phase_eligible_gt",
        )
        inferred_peak_eligible = (
            is_true
            and is_dynamic
            and abs(beta0) > math.hypot(beta_cos, beta_sin) + 1e-12
        )
        is_peak_eligible = _boolean(
            peak_field, default=inferred_peak_eligible
        )
        edge = TruthEdge(
            source=source,
            target=target,
            is_true=is_true,
            is_dynamic=is_dynamic,
            is_candidate=is_candidate,
            is_primary=is_primary and source != target,
            is_peak_eligible=is_peak_eligible,
            beta0=beta0,
            beta_cos=beta_cos,
            beta_sin=beta_sin,
        )
        if edge.key in output:
            raise ContractError(f"duplicate universe edge: {source}->{target}")
        output[edge.key] = edge
    if not output:
        raise ContractError("universe filter selected zero rows")
    return output


def read_prediction_edges(path: Path) -> dict[tuple[str, str], PredictionEdge]:
    output: dict[tuple[str, str], PredictionEdge] = {}
    for row in _rows(path):
        source = _field(row, "regulator", "source", "tf")
        target = _field(row, "target", "gene")
        if source is None or target is None:
            raise ContractError("prediction edges require regulator/source and target")
        score = _number(_field(row, "topology_score", "score", "importance"))
        if score < 0:
            raise ContractError("topology_score must be non-negative")
        static_raw = _field(row, "static_weight", "signed_weight", "weight")
        coefficient_names = (
            _field(row, "beta0", "beta0_pred"),
            _field(row, "beta_cos", "beta_cos_pred"),
            _field(row, "beta_sin", "beta_sin_pred"),
        )
        if any(value is not None for value in coefficient_names) and not all(
            value is not None for value in coefficient_names
        ):
            raise ContractError("prediction Fourier coefficients must be all present or all absent")
        edge = PredictionEdge(
            source=source,
            target=target,
            topology_score=score,
            static_weight=None if static_raw is None else _number(static_raw),
            beta0=None if coefficient_names[0] is None else _number(coefficient_names[0]),
            beta_cos=None if coefficient_names[1] is None else _number(coefficient_names[1]),
            beta_sin=None if coefficient_names[2] is None else _number(coefficient_names[2]),
        )
        if edge.key in output:
            raise ContractError(f"duplicate prediction edge: {source}->{target}")
        output[edge.key] = edge
    return output


def read_prediction_curves(
    path: Path, *, phase_steps: int
) -> dict[tuple[str, str], list[float]]:
    output: dict[tuple[str, str], dict[int, float]] = {}
    for row in _rows(path):
        source = _field(row, "regulator", "source", "tf")
        target = _field(row, "target", "gene")
        if source is None or target is None:
            raise ContractError("prediction curves require regulator/source and target")
        index_raw = _field(row, "phase_index")
        if index_raw is None:
            time_h = _number(_field(row, "time_h", "phase_h"))
            index_float = time_h * phase_steps / 24.0
            index = int(round(index_float)) % phase_steps
            if abs(index_float - round(index_float)) > 1e-8:
                raise ContractError("prediction curve time is not on the fixed phase grid")
        else:
            index = int(index_raw)
        if index < 0 or index >= phase_steps:
            raise ContractError("phase_index is outside the fixed phase grid")
        value = _number(_field(row, "pred_weight", "weight", "weight_pred"))
        key = (source, target)
        edge_curve = output.setdefault(key, {})
        if index in edge_curve:
            raise ContractError(f"duplicate curve point: {source}->{target}, phase={index}")
        edge_curve[index] = value
    result: dict[tuple[str, str], list[float]] = {}
    for key, curve in output.items():
        if set(curve) != set(range(phase_steps)):
            raise ContractError(f"prediction curve must contain exactly {phase_steps} points: {key}")
        result[key] = [curve[index] for index in range(phase_steps)]
    return result


def read_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    required = {
        "schema_version",
        "method_id",
        "method_version",
        "method_source_url",
        "method_source_revision",
        "dataset_id",
        "replicate_id",
        "bootstrap_block_id",
        "cell_type",
        "function_output_type",
        "command",
        "seed",
        "input_hashes",
        "environment_lock_sha256",
        "adapter_version",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise ContractError(f"prediction manifest missing fields: {', '.join(missing)}")
    if manifest["schema_version"] != "1.0":
        raise ContractError("unsupported prediction manifest schema_version")
    if manifest["function_output_type"] not in {"continuous", "static", "none"}:
        raise ContractError("function_output_type must be continuous, static, or none")
    for name in (
        "method_id",
        "method_version",
        "method_source_url",
        "method_source_revision",
        "dataset_id",
        "replicate_id",
        "bootstrap_block_id",
        "cell_type",
        "command",
        "adapter_version",
    ):
        if not isinstance(manifest[name], str) or not manifest[name].strip():
            raise ContractError(f"prediction manifest {name} must be a non-empty string")
    if not isinstance(manifest["input_hashes"], dict) or not manifest["input_hashes"]:
        raise ContractError("input_hashes must be a non-empty object")
    sha256_pattern = re.compile(r"^[0-9a-fA-F]{64}$")
    invalid_hashes = [
        name
        for name, value in manifest["input_hashes"].items()
        if not isinstance(value, str) or sha256_pattern.fullmatch(value) is None
    ]
    if invalid_hashes:
        raise ContractError(
            "input_hashes must contain SHA-256 values: " + ", ".join(invalid_hashes)
        )
    environment_hash = manifest["environment_lock_sha256"]
    if (
        not isinstance(environment_hash, str)
        or sha256_pattern.fullmatch(environment_hash) is None
    ):
        raise ContractError("environment_lock_sha256 must be a SHA-256 value")
    return manifest


def read_tf_axis(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        raise ContractError("TF axis is empty")
    if "," in lines[0]:
        rows = _rows(path)
        names = [
            _field(row, "regulator", "source", "tf", "gene") for row in rows
        ]
        if any(name is None for name in names):
            raise ContractError("TF axis CSV needs regulator/source/tf/gene column")
        axis = [str(name) for name in names]
    else:
        if lines[0].lower() in {"regulator", "source", "tf", "gene"}:
            lines = lines[1:]
        axis = lines
    if not axis or any(not name for name in axis) or len(axis) != len(set(axis)):
        raise ContractError("TF axis must contain unique non-empty names")
    return axis


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
