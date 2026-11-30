from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .io import sha256_file, write_csv, write_json
from .metrics import (
    average_precision,
    median,
    roc_auc,
)


ZT_HOURS = (0, 4, 8, 12, 16, 20)
SCHEME2_EVALUATION_ID = "scheme2_time_resolved_sparse_v4"
SELECTION_POLICIES = ("global_rms", "per_zt")


class Scheme2Error(ValueError):
    pass


@dataclass(frozen=True)
class Scheme2TruthEdge:
    source: str
    target: str
    is_true: bool
    beta0: float
    beta_cos: float
    beta_sin: float

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)

    def weight(self, hour: int) -> float:
        theta = 2.0 * math.pi * float(hour) / 24.0
        return self.beta0 + self.beta_cos * math.cos(theta) + self.beta_sin * math.sin(theta)


@dataclass(frozen=True)
class Scheme2Prediction:
    source: str
    target: str
    topology_score: float
    method_kind: str
    static_weight: float | None = None
    beta0: float | None = None
    beta_cos: float | None = None
    beta_sin: float | None = None
    six_zt: tuple[float, ...] | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)

    @property
    def is_signed(self) -> bool:
        return self.method_kind in {"static_signed", "continuous_fourier", "six_zt_signed"}

    def weight(self, hour: int) -> float:
        if self.method_kind == "score_only":
            return self.topology_score
        if self.method_kind == "static_signed":
            if self.static_weight is None:
                raise Scheme2Error("static prediction is missing its signed weight")
            return self.static_weight
        if self.method_kind == "continuous_fourier":
            if self.beta0 is None or self.beta_cos is None or self.beta_sin is None:
                raise Scheme2Error("continuous prediction is missing Fourier coefficients")
            theta = 2.0 * math.pi * float(hour) / 24.0
            return self.beta0 + self.beta_cos * math.cos(theta) + self.beta_sin * math.sin(theta)
        if self.method_kind in {"six_zt", "six_zt_signed"}:
            if self.six_zt is None:
                raise Scheme2Error("six-ZT prediction is missing weights")
            try:
                return self.six_zt[ZT_HOURS.index(hour)]
            except ValueError as error:
                raise Scheme2Error(f"unsupported ZT hour: {hour}") from error
        raise Scheme2Error(f"unsupported method kind: {self.method_kind}")

    def selection_magnitude(self) -> float:
        """Return the GT-blind absolute-weight magnitude used for sparse selection."""
        if self.method_kind == "score_only":
            return abs(self.topology_score)
        if self.method_kind == "static_signed":
            if self.static_weight is None:
                raise Scheme2Error("static prediction is missing its signed weight")
            return abs(self.static_weight)
        if self.method_kind == "continuous_fourier":
            if self.beta0 is None or self.beta_cos is None or self.beta_sin is None:
                raise Scheme2Error("continuous prediction is missing Fourier coefficients")
            return math.sqrt(
                self.beta0 * self.beta0
                + 0.5 * (self.beta_cos * self.beta_cos + self.beta_sin * self.beta_sin)
            )
        if self.method_kind in {"six_zt", "six_zt_signed"}:
            if self.six_zt is None:
                raise Scheme2Error("six-ZT prediction is missing weights")
            return math.sqrt(sum(value * value for value in self.six_zt) / len(self.six_zt))
        raise Scheme2Error(f"unsupported method kind: {self.method_kind}")


def _field(row: dict[str, str], *names: str) -> str | None:
    for name in names:
        value = row.get(name)
        if value is not None and value.strip() != "":
            return value.strip()
    return None


def _boolean(value: str | None, *, default: bool | None = None) -> bool:
    if value is None:
        if default is None:
            raise Scheme2Error("required boolean value is missing")
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y"}:
        return True
    if normalized in {"0", "false", "f", "no", "n"}:
        return False
    raise Scheme2Error(f"invalid boolean value: {value!r}")


def _number(value: str | None, *, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise Scheme2Error("required numeric value is missing")
        return default
    result = float(value)
    if not math.isfinite(result):
        raise Scheme2Error(f"numeric value must be finite: {value!r}")
    return result


def _filtered_row(
    row: dict[str, str], *, cell_type: str, scenario: str | None, seed: str | None
) -> bool:
    row_cell_type = _field(row, "cell_type")
    if row_cell_type is None:
        raise Scheme2Error("universe row lacks requested cell_type")
    if row_cell_type is not None and row_cell_type != cell_type:
        return False
    row_scenario = _field(row, "scenario")
    if scenario is not None and row_scenario is None:
        raise Scheme2Error("universe row lacks requested scenario")
    if scenario is not None and row_scenario is not None and row_scenario != scenario:
        return False
    row_seed = _field(row, "seed")
    if seed is not None and row_seed is None:
        raise Scheme2Error("universe row lacks requested seed")
    if seed is not None and row_seed is not None and row_seed != seed:
        return False
    return True


def _read_universe(
    path: Path,
    *,
    cell_type: str,
    scenario: str | None,
    seed: str | None,
    target_filter: set[str] | None = None,
) -> tuple[dict[tuple[str, str], Scheme2TruthEdge], list[str], list[str]]:
    edges: dict[tuple[str, str], Scheme2TruthEdge] = {}
    source_axis: list[str] = []
    target_axis: list[str] = []
    seen_sources: set[str] = set()
    seen_targets: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise Scheme2Error(f"universe CSV has no header: {path}")
        for row in reader:
            if not _filtered_row(
                row, cell_type=cell_type, scenario=scenario, seed=seed
            ):
                continue
            source = _field(row, "regulator", "source", "tf")
            target = _field(row, "target", "gene")
            if source is None or target is None:
                raise Scheme2Error("universe requires regulator/source and target columns")
            if target_filter is not None and target not in target_filter:
                continue
            if source == target:
                continue
            if not _boolean(_field(row, "is_candidate"), default=True):
                continue
            if not _boolean(
                _field(row, "is_primary_evaluation_universe"), default=True
            ):
                continue
            is_true = _boolean(_field(row, "is_true_edge"))
            beta0 = _number(_field(row, "beta0_gt", "beta0"), default=0.0)
            beta_cos = _number(_field(row, "beta_cos_gt", "beta_cos"), default=0.0)
            beta_sin = _number(_field(row, "beta_sin_gt", "beta_sin"), default=0.0)
            if not is_true and any(
                abs(value) > 1e-12 for value in (beta0, beta_cos, beta_sin)
            ):
                raise Scheme2Error(
                    f"negative universe edge has non-zero GT coefficients: {source}->{target}"
                )
            edge = Scheme2TruthEdge(
                source=source,
                target=target,
                is_true=is_true,
                beta0=beta0,
                beta_cos=beta_cos,
                beta_sin=beta_sin,
            )
            if edge.key in edges:
                raise Scheme2Error(f"duplicate universe edge: {source}->{target}")
            edges[edge.key] = edge
            if source not in seen_sources:
                source_axis.append(source)
                seen_sources.add(source)
            if target not in seen_targets:
                target_axis.append(target)
                seen_targets.add(target)
    if not edges:
        raise Scheme2Error(f"universe filter selected zero rows for {cell_type}")
    if not any(edge.is_true for edge in edges.values()):
        raise Scheme2Error(f"universe contains no GT-positive edge for {cell_type}")
    return edges, source_axis, target_axis


def _read_name_axis(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        raise Scheme2Error(f"axis is empty: {path}")
    names = [line.split(",", 1)[0].strip().strip('"') for line in lines]
    if names[0].lower() in {"target", "gene", "gene_id"}:
        names = names[1:]
    if not names or len(names) != len(set(names)):
        raise Scheme2Error(f"axis must contain unique non-empty identifiers: {path}")
    return names


def align_universe_to_candidate_edges(
    *,
    gt_edges_path: Path,
    candidate_edges_path: Path,
    output_dir: Path,
    cell_types: Sequence[str],
    scenario: str | None = None,
    seed: str | None = None,
    candidate_source_column: str | None = None,
    candidate_target_column: str | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise Scheme2Error(f"output already exists: {output_dir}")
    if not cell_types or len(cell_types) != len(set(cell_types)):
        raise Scheme2Error("cell_types must contain unique non-empty values")

    with candidate_edges_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise Scheme2Error(f"candidate edge CSV has no header: {candidate_edges_path}")
        source_name = _pick_column(
            reader.fieldnames,
            candidate_source_column,
            ("source", "regulator", "tf"),
            "candidate source",
        )
        target_name = _pick_column(
            reader.fieldnames,
            candidate_target_column,
            ("target", "gene"),
            "candidate target",
        )
        candidate_edges: list[tuple[str, str]] = []
        candidate_set: set[tuple[str, str]] = set()
        for row in reader:
            source = _field(row, source_name)
            target = _field(row, target_name)
            if source is None or target is None:
                raise Scheme2Error("candidate edge source and target must be non-empty")
            if source == target:
                continue
            key = (source, target)
            if key in candidate_set:
                raise Scheme2Error(f"duplicate candidate edge: {source}->{target}")
            candidate_set.add(key)
            candidate_edges.append(key)
    if not candidate_edges:
        raise Scheme2Error("candidate edge file contains zero non-self edges")

    gt_by_cell: dict[str, dict[tuple[str, str], dict[str, str]]] = {
        cell_type: {} for cell_type in cell_types
    }
    observed_scenarios: set[str] = set()
    observed_seeds: set[str] = set()
    with gt_edges_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise Scheme2Error(f"GT edge CSV has no header: {gt_edges_path}")
        for row in reader:
            cell_type = _field(row, "cell_type")
            if cell_type not in gt_by_cell:
                continue
            if not _filtered_row(row, cell_type=cell_type, scenario=scenario, seed=seed):
                continue
            if not _boolean(_field(row, "is_true_edge"), default=True):
                continue
            source = _field(row, "regulator", "source", "tf")
            target = _field(row, "target", "gene")
            if source is None or target is None:
                raise Scheme2Error("GT edge source and target must be non-empty")
            if source == target:
                continue
            beta0 = _number(_field(row, "beta0_gt", "beta0"), default=0.0)
            beta_cos = _number(_field(row, "beta_cos_gt", "beta_cos"), default=0.0)
            beta_sin = _number(_field(row, "beta_sin_gt", "beta_sin"), default=0.0)
            key = (source, target)
            if key in gt_by_cell[cell_type]:
                raise Scheme2Error(f"duplicate GT edge for {cell_type}: {source}->{target}")
            normalized = dict(row)
            normalized["beta0_gt"] = str(beta0)
            normalized["beta_cos_gt"] = str(beta_cos)
            normalized["beta_sin_gt"] = str(beta_sin)
            gt_by_cell[cell_type][key] = normalized
            row_scenario = _field(row, "scenario")
            row_seed = _field(row, "seed")
            if row_scenario is not None:
                observed_scenarios.add(row_scenario)
            if row_seed is not None:
                observed_seeds.add(row_seed)
    empty_cells = [cell_type for cell_type, edges in gt_by_cell.items() if not edges]
    if empty_cells:
        raise Scheme2Error("GT contains zero true edges for: " + ", ".join(empty_cells))

    if scenario is None:
        if len(observed_scenarios) != 1:
            raise Scheme2Error("GT scenario is ambiguous; pass --scenario explicitly")
        scenario_value = next(iter(observed_scenarios))
    else:
        scenario_value = scenario
    if seed is None:
        if len(observed_seeds) != 1:
            raise Scheme2Error("GT seed is ambiguous; pass --seed explicitly")
        seed_value = next(iter(observed_seeds))
    else:
        seed_value = seed

    fields = [
        "scenario",
        "seed",
        "cell_type",
        "regulator",
        "target",
        "is_candidate",
        "is_primary_evaluation_universe",
        "is_true_edge",
        "is_dynamic_gt",
        "is_skeleton_false_negative",
        "is_skeleton_false_positive",
        "beta0_gt",
        "beta_cos_gt",
        "beta_sin_gt",
        "amplitude_gt",
        "phase_rad_gt",
        "relationship_class_gt",
        "evidence_source_gt",
        "prior_score_gt",
        "target_rank_gt",
        "is_within_primary_top_k_gt",
        "gt_selection_source",
        "is_curated_core_clock_gt",
        "absolute_amplitude_gt",
        "relative_amplitude_gt",
        "phase_h_gt",
        "period_h",
        "function",
    ]

    def output_row(
        *,
        cell_type: str,
        source: str,
        target: str,
        truth: dict[str, str] | None,
        is_candidate: bool,
    ) -> dict[str, Any]:
        is_true = truth is not None
        return {
            "scenario": scenario_value,
            "seed": seed_value,
            "cell_type": cell_type,
            "regulator": source,
            "target": target,
            "is_candidate": is_candidate,
            "is_primary_evaluation_universe": is_candidate,
            "is_true_edge": is_true,
            "is_dynamic_gt": (
                False
                if truth is None
                else _boolean(_field(truth, "is_dynamic_gt"), default=False)
            ),
            "is_skeleton_false_negative": is_true and not is_candidate,
            "is_skeleton_false_positive": is_candidate and not is_true,
            "beta0_gt": 0.0 if truth is None else _number(_field(truth, "beta0_gt", "beta0"), default=0.0),
            "beta_cos_gt": 0.0 if truth is None else _number(_field(truth, "beta_cos_gt", "beta_cos"), default=0.0),
            "beta_sin_gt": 0.0 if truth is None else _number(_field(truth, "beta_sin_gt", "beta_sin"), default=0.0),
            "amplitude_gt": "" if truth is None else (_field(truth, "amplitude_gt", "amplitude") or ""),
            "phase_rad_gt": "" if truth is None else (_field(truth, "phase_rad_gt", "phase_rad") or ""),
            "relationship_class_gt": "" if truth is None else (_field(truth, "relationship_class_gt") or ""),
            "evidence_source_gt": "" if truth is None else (_field(truth, "evidence_source_gt") or ""),
            "prior_score_gt": "" if truth is None else (_field(truth, "prior_score_gt") or ""),
            "target_rank_gt": "" if truth is None else (_field(truth, "target_rank_gt") or ""),
            "is_within_primary_top_k_gt": "" if truth is None else (_field(truth, "is_within_primary_top_k_gt") or ""),
            "gt_selection_source": "" if truth is None else (_field(truth, "gt_selection_source") or ""),
            "is_curated_core_clock_gt": "" if truth is None else (_field(truth, "is_curated_core_clock_gt") or ""),
            "absolute_amplitude_gt": "" if truth is None else (_field(truth, "absolute_amplitude_gt") or ""),
            "relative_amplitude_gt": "" if truth is None else (_field(truth, "relative_amplitude_gt") or ""),
            "phase_h_gt": "" if truth is None else (_field(truth, "phase_h_gt", "phase_h") or ""),
            "period_h": "" if truth is None else (_field(truth, "period_h") or ""),
            "function": "" if truth is None else (_field(truth, "function") or ""),
        }

    output_dir.mkdir(parents=True)
    candidate_output = output_dir / "candidate_edges.csv"
    with candidate_output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("source", "target", "is_candidate"),
            lineterminator="\n",
        )
        writer.writeheader()
        for source, target in candidate_edges:
            writer.writerow({"source": source, "target": target, "is_candidate": True})

    aligned_output = output_dir / "aligned_evaluation_universe.csv"
    false_negative_output = output_dir / "skeleton_false_negative_gt_edges.csv"
    cell_summaries: list[dict[str, Any]] = []
    with aligned_output.open("x", encoding="utf-8", newline="") as aligned_handle, false_negative_output.open(
        "x", encoding="utf-8", newline=""
    ) as false_negative_handle:
        aligned_writer = csv.DictWriter(aligned_handle, fieldnames=fields, lineterminator="\n")
        false_negative_writer = csv.DictWriter(
            false_negative_handle, fieldnames=fields, lineterminator="\n"
        )
        aligned_writer.writeheader()
        false_negative_writer.writeheader()
        for cell_type in cell_types:
            truth = gt_by_cell[cell_type]
            primary_true = 0
            for source, target in candidate_edges:
                gt_row = truth.get((source, target))
                primary_true += int(gt_row is not None)
                aligned_writer.writerow(
                    output_row(
                        cell_type=cell_type,
                        source=source,
                        target=target,
                        truth=gt_row,
                        is_candidate=True,
                    )
                )
            false_negative_keys = sorted(set(truth) - candidate_set)
            for source, target in false_negative_keys:
                false_negative_writer.writerow(
                    output_row(
                        cell_type=cell_type,
                        source=source,
                        target=target,
                        truth=truth[(source, target)],
                        is_candidate=False,
                    )
                )
            cell_summaries.append(
                {
                    "cell_type": cell_type,
                    "n_candidate_edges": len(candidate_edges),
                    "n_gt_edges_total": len(truth),
                    "n_primary_gt_edges": primary_true,
                    "n_skeleton_false_negative_gt_edges": len(false_negative_keys),
                    "candidate_gt_recall": primary_true / len(truth),
                }
            )

    manifest = {
        "schema_version": "1.0",
        "technical_status": "PASS",
        "benchmark_scheme": "scheme2_candidate_aligned_universe",
        "candidate_definition": "unique non-self source-target pairs from the frozen candidate edge file",
        "primary_gt_definition": "GT true edge present in the frozen candidate skeleton",
        "scenario": scenario_value,
        "seed": seed_value,
        "n_candidate_edges": len(candidate_edges),
        "cell_types": cell_summaries,
        "input_hashes": {
            "gt_edges": sha256_file(gt_edges_path),
            "candidate_edges": sha256_file(candidate_edges_path),
        },
        "files": {
            path.name: sha256_file(path)
            for path in (candidate_output, aligned_output, false_negative_output)
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _pick_column(
    fieldnames: Sequence[str], explicit: str | None, candidates: Sequence[str], label: str
) -> str:
    if explicit is not None:
        if explicit not in fieldnames:
            raise Scheme2Error(f"{label} column is absent: {explicit}")
        return explicit
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    raise Scheme2Error(f"could not infer {label} column from {list(fieldnames)}")


def _read_predictions(
    path: Path,
    *,
    method_kind: str,
    source_column: str | None,
    target_column: str | None,
    score_column: str | None,
    weight_column: str | None,
) -> dict[tuple[str, str], Scheme2Prediction]:
    allowed_kinds = {
        "score_only",
        "static_signed",
        "continuous_fourier",
        "six_zt",
        "six_zt_signed",
    }
    if method_kind not in allowed_kinds:
        raise Scheme2Error(f"method_kind must be one of {sorted(allowed_kinds)}")
    output: dict[tuple[str, str], Scheme2Prediction] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise Scheme2Error(f"prediction CSV has no header: {path}")
        fields = reader.fieldnames
        source_name = _pick_column(
            fields, source_column, ("source", "regulator", "tf"), "source"
        )
        target_name = _pick_column(
            fields, target_column, ("target", "gene"), "target"
        )
        score_name = _pick_column(
            fields,
            score_column,
            ("topology_score", "score", "importance", "raw_rms", "dictys_rms"),
            "topology score",
        )
        static_name: str | None = None
        if method_kind == "static_signed":
            static_name = _pick_column(
                fields,
                weight_column,
                ("static_weight", "signed_weight", "weight"),
                "static weight",
            )
        if method_kind == "continuous_fourier":
            for required in ("beta0", "beta_cos", "beta_sin"):
                if required not in fields:
                    raise Scheme2Error(f"continuous prediction lacks {required}")
        if method_kind in {"six_zt", "six_zt_signed"}:
            missing = [f"ZT{hour}" for hour in ZT_HOURS if f"ZT{hour}" not in fields]
            if missing:
                raise Scheme2Error("six-ZT prediction lacks columns: " + ", ".join(missing))
        for row in reader:
            source = row[source_name].strip()
            target = row[target_name].strip()
            if not source or not target:
                raise Scheme2Error("prediction source and target must be non-empty")
            if source == target:
                continue
            score = _number(row.get(score_name))
            if score < 0:
                raise Scheme2Error("topology score must be non-negative")
            prediction = Scheme2Prediction(
                source=source,
                target=target,
                topology_score=score,
                method_kind=method_kind,
                static_weight=(
                    None if static_name is None else _number(row.get(static_name))
                ),
                beta0=(
                    None
                    if method_kind != "continuous_fourier"
                    else _number(row.get("beta0"))
                ),
                beta_cos=(
                    None
                    if method_kind != "continuous_fourier"
                    else _number(row.get("beta_cos"))
                ),
                beta_sin=(
                    None
                    if method_kind != "continuous_fourier"
                    else _number(row.get("beta_sin"))
                ),
                six_zt=(
                    None
                    if method_kind not in {"six_zt", "six_zt_signed"}
                    else tuple(_number(row.get(f"ZT{hour}")) for hour in ZT_HOURS)
                ),
            )
            if prediction.key in output:
                raise Scheme2Error(f"duplicate prediction edge: {source}->{target}")
            output[prediction.key] = prediction
    if not output:
        raise Scheme2Error("prediction file contains zero non-self edges")
    return output


def _mean(values: Iterable[float]) -> float:
    data = list(values)
    return sum(data) / len(data) if data else math.nan


def _root_mean_square_error(differences: Sequence[float]) -> float:
    return math.sqrt(_mean(value * value for value in differences))


def _metric_set(differences: Sequence[float]) -> dict[str, float]:
    absolute = [abs(value) for value in differences]
    return {
        "difference_sum": sum(differences),
        "absolute_difference_sum": sum(absolute),
        "bias": _mean(differences),
        "mae": _mean(absolute),
        "mse": _mean(value * value for value in differences),
        "medae": median(absolute),
        "rmse": _root_mean_square_error(differences),
    }


def _null_metric_set() -> dict[str, None]:
    return {
        name: None
        for name in (
            "difference_sum",
            "absolute_difference_sum",
            "bias",
            "mae",
            "mse",
            "medae",
            "rmse",
        )
    }


def _write_axes(
    output_dir: Path, source_axis: Sequence[str], target_axis: Sequence[str]
) -> None:
    write_csv(
        output_dir / "tf_axis.csv",
        [
            {"matrix_row_1based": index, "tf": name}
            for index, name in enumerate(source_axis, start=1)
        ],
    )
    write_csv(
        output_dir / "target_axis.csv",
        [
            {"matrix_column_1based": index, "target": name}
            for index, name in enumerate(target_axis, start=1)
        ],
    )


def _write_binary_adjacency(
    path: Path,
    *,
    source_axis: Sequence[str],
    target_axis: Sequence[str],
    selected_keys: Iterable[tuple[str, str]],
    description: str,
) -> None:
    source_index = {name: index for index, name in enumerate(source_axis, start=1)}
    target_index = {name: index for index, name in enumerate(target_axis, start=1)}
    selected = sorted(selected_keys)
    if any(source not in source_index or target not in target_index for source, target in selected):
        raise Scheme2Error("selected edge is outside the registered matrix axes")
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("%%MatrixMarket matrix coordinate integer general\n")
        handle.write(f"% rows are TFs; columns are target genes; values are {description}\n")
        handle.write(f"{len(source_axis)} {len(target_axis)} {len(selected)}\n")
        for source, target in selected:
            handle.write(f"{source_index[source]} {target_index[target]} 1\n")


def _selection_rows(
    *,
    selected_keys: Iterable[tuple[str, str]],
    predictions: Mapping[tuple[str, str], Scheme2Prediction],
    universe: Mapping[tuple[str, str], Scheme2TruthEdge],
    magnitude_by_key: Mapping[tuple[str, str], float],
    zt: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source, target in sorted(selected_keys):
        prediction = predictions[(source, target)]
        row: dict[str, Any] = {
            "edge_id": f"{source}|||{target}",
            "source": source,
            "target": target,
            "selection_magnitude": magnitude_by_key[(source, target)],
            "topology_score": prediction.topology_score,
            "is_true_edge": universe[(source, target)].is_true,
        }
        if zt is not None:
            row["ZT"] = zt
            row["weight_at_zt"] = prediction.weight(zt)
        rows.append(row)
    return rows


def export_gt_matrices(
    *,
    universe_path: Path,
    output_dir: Path,
    cell_types: Sequence[str],
    scenario: str | None = None,
    seed: str | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise Scheme2Error(f"output already exists: {output_dir}")
    if not cell_types or len(set(cell_types)) != len(cell_types):
        raise Scheme2Error("cell_types must be a unique non-empty sequence")
    payloads: list[tuple[str, dict[tuple[str, str], Scheme2TruthEdge], list[str], list[str]]] = []
    for cell_type in cell_types:
        edges, source_axis, target_axis = _read_universe(
            universe_path,
            cell_type=cell_type,
            scenario=scenario,
            seed=seed,
        )
        payloads.append((cell_type, edges, source_axis, target_axis))

    output_dir.mkdir(parents=True)
    cell_summaries: list[dict[str, Any]] = []
    for cell_type, edges, source_axis, target_axis in payloads:
        cell_dir = output_dir / cell_type
        cell_dir.mkdir()
        positive = sorted(
            (edge for edge in edges.values() if edge.is_true),
            key=lambda edge: (edge.source, edge.target),
        )
        source_index = {name: index + 1 for index, name in enumerate(source_axis)}
        target_index = {name: index + 1 for index, name in enumerate(target_axis)}
        write_csv(
            cell_dir / "tf_axis.csv",
            [
                {"matrix_row_1based": index, "tf": name}
                for name, index in source_index.items()
            ],
        )
        write_csv(
            cell_dir / "target_axis.csv",
            [
                {"matrix_column_1based": index, "target": name}
                for name, index in target_index.items()
            ],
        )
        matrix_path = cell_dir / "gt_tf_by_tg_adjacency.mtx"
        with matrix_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("%%MatrixMarket matrix coordinate integer general\n")
            handle.write("% rows are TFs; columns are target genes; values are GT edge existence\n")
            handle.write(f"{len(source_axis)} {len(target_axis)} {len(positive)}\n")
            for edge in positive:
                handle.write(f"{source_index[edge.source]} {target_index[edge.target]} 1\n")

        edge_rows: list[dict[str, Any]] = []
        weight_rows: list[dict[str, Any]] = []
        weight_long_rows: list[dict[str, Any]] = []
        for edge in positive:
            edge_id = f"{edge.source}|||{edge.target}"
            edge_rows.append(
                {
                    "edge_id": edge_id,
                    "source": edge.source,
                    "target": edge.target,
                    "beta0_gt": edge.beta0,
                    "beta_cos_gt": edge.beta_cos,
                    "beta_sin_gt": edge.beta_sin,
                }
            )
            weights = {f"ZT{hour}": edge.weight(hour) for hour in ZT_HOURS}
            weight_rows.append(
                {"edge_id": edge_id, "source": edge.source, "target": edge.target, **weights}
            )
            for hour in ZT_HOURS:
                weight_long_rows.append(
                    {
                        "edge_id": edge_id,
                        "source": edge.source,
                        "target": edge.target,
                        "ZT": hour,
                        "weight_gt": weights[f"ZT{hour}"],
                    }
                )
        write_csv(cell_dir / "gt_edges.csv", edge_rows)
        write_csv(cell_dir / "gt_weights_6zt.csv", weight_rows)
        write_csv(cell_dir / "gt_weights_6zt_long.csv", weight_long_rows)
        files = sorted(path for path in cell_dir.iterdir() if path.is_file())
        manifest = {
            "schema_version": "1.0",
            "cell_type": cell_type,
            "edge_definition": "non-self candidate edge with is_true_edge=true",
            "matrix_orientation": "rows=TF; columns=target gene",
            "zt_hours": list(ZT_HOURS),
            "n_candidate_edges": len(edges),
            "n_true_edges": len(positive),
            "n_tf": len(source_axis),
            "n_target": len(target_axis),
            "source_universe_sha256": sha256_file(universe_path),
            "files": {path.name: sha256_file(path) for path in files},
        }
        write_json(cell_dir / "manifest.json", manifest)
        cell_summaries.append(manifest)
    root_manifest = {
        "schema_version": "1.0",
        "benchmark_scheme": "scheme2_six_zt_intersection_supplement",
        "source_universe": str(universe_path.resolve()),
        "source_universe_sha256": sha256_file(universe_path),
        "scenario_filter": scenario,
        "seed_filter": seed,
        "zt_hours": list(ZT_HOURS),
        "cell_types": cell_summaries,
    }
    write_json(output_dir / "manifest.json", root_manifest)
    return root_manifest


def export_prediction_6zt_matrix(
    *,
    universe_path: Path,
    prediction_path: Path,
    output_dir: Path,
    method_id: str,
    method_kind: str,
    cell_type: str,
    scenario: str | None = None,
    seed: str | None = None,
    source_column: str | None = None,
    target_column: str | None = None,
    score_column: str | None = None,
    weight_column: str | None = None,
    target_axis_path: Path | None = None,
) -> dict[str, Any]:
    """Export one method's full shared-universe six-ZT table and matrix axes.

    This is a lossless interface export, not a sparse-network evaluation.  A
    candidate edge missing from the native method output is explicitly encoded
    as zero and counted in the manifest.
    """
    if output_dir.exists():
        raise Scheme2Error(f"output already exists: {output_dir}")
    if not method_id.strip():
        raise Scheme2Error("method_id must be non-empty")
    target_filter = (
        None if target_axis_path is None else set(_read_name_axis(target_axis_path))
    )
    universe, source_axis, target_axis = _read_universe(
        universe_path,
        cell_type=cell_type,
        scenario=scenario,
        seed=seed,
        target_filter=target_filter,
    )
    raw_predictions = _read_predictions(
        prediction_path,
        method_kind=method_kind,
        source_column=source_column,
        target_column=target_column,
        score_column=score_column,
        weight_column=weight_column,
    )
    predictions = {key: value for key, value in raw_predictions.items() if key in universe}
    rows: list[dict[str, Any]] = []
    supported_keys: set[tuple[str, str]] = set()
    for key in sorted(universe):
        prediction = predictions.get(key)
        weights = {
            f"ZT{hour}": 0.0 if prediction is None else prediction.weight(hour)
            for hour in ZT_HOURS
        }
        if any(value != 0.0 for value in weights.values()):
            supported_keys.add(key)
        rows.append(
            {
                "edge_id": f"{key[0]}|||{key[1]}",
                "source": key[0],
                "target": key[1],
                "topology_score": 0.0 if prediction is None else prediction.topology_score,
                "selection_rms": (
                    0.0 if prediction is None else prediction.selection_magnitude()
                ),
                **weights,
            }
        )

    output_dir.mkdir(parents=True)
    _write_axes(output_dir, source_axis, target_axis)
    _write_binary_adjacency(
        output_dir / "predicted_tf_by_tg_support.mtx",
        source_axis=source_axis,
        target_axis=target_axis,
        selected_keys=supported_keys,
        description="nonzero predicted weight at one or more of the six ZTs",
    )
    write_csv(output_dir / "predicted_weights_6zt.csv", rows)
    output_files = sorted(path for path in output_dir.iterdir() if path.is_file())
    manifest = {
        "schema_version": "1.0",
        "artifact": "scheme2_full_candidate_prediction_matrix",
        "method_id": method_id,
        "method_kind": method_kind,
        "cell_type": cell_type,
        "matrix_orientation": "rows=TF; columns=target gene",
        "zt_hours": list(ZT_HOURS),
        "n_candidate_edges": len(universe),
        "n_prediction_edges_native": len(raw_predictions),
        "n_prediction_edges_in_shared_universe": len(predictions),
        "n_prediction_edges_missing_from_shared_universe": len(universe) - len(predictions),
        "n_prediction_edges_outside_shared_universe": len(raw_predictions) - len(predictions),
        "n_nonzero_weight_support_edges": len(supported_keys),
        "source_universe": str(universe_path.resolve()),
        "source_universe_sha256": sha256_file(universe_path),
        "prediction": str(prediction_path.resolve()),
        "prediction_sha256": sha256_file(prediction_path),
        "target_axis": None if target_axis_path is None else str(target_axis_path.resolve()),
        "target_axis_sha256": (
            None if target_axis_path is None else sha256_file(target_axis_path)
        ),
        "files": {path.name: sha256_file(path) for path in output_files},
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def assemble_six_zt_predictions(
    *,
    universe_path: Path,
    prediction_paths: Mapping[int, Path],
    output_dir: Path,
    method_id: str,
    cell_type: str,
    scenario: str | None = None,
    seed: str | None = None,
    source_column: str | None = None,
    target_column: str | None = None,
    score_column: str | None = None,
    weight_column: str | None = None,
    target_axis_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble six independently fitted static networks into one signed table."""
    if output_dir.exists():
        raise Scheme2Error(f"output already exists: {output_dir}")
    if set(prediction_paths) != set(ZT_HOURS):
        raise Scheme2Error(
            "prediction_paths must provide exactly ZT0, ZT4, ZT8, ZT12, ZT16, and ZT20"
        )
    target_filter = (
        None if target_axis_path is None else set(_read_name_axis(target_axis_path))
    )
    universe, source_axis, target_axis = _read_universe(
        universe_path,
        cell_type=cell_type,
        scenario=scenario,
        seed=seed,
        target_filter=target_filter,
    )
    per_zt: dict[int, dict[tuple[str, str], Scheme2Prediction]] = {}
    native_counts: dict[str, int] = {}
    for hour in ZT_HOURS:
        path = prediction_paths[hour]
        native = _read_predictions(
            path,
            method_kind="static_signed",
            source_column=source_column,
            target_column=target_column,
            score_column=score_column,
            weight_column=weight_column,
        )
        native_counts[f"ZT{hour}"] = len(native)
        per_zt[hour] = {key: value for key, value in native.items() if key in universe}

    output_dir.mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    supported_keys: set[tuple[str, str]] = set()
    for key in sorted(universe):
        weights = tuple(
            0.0 if key not in per_zt[hour] else per_zt[hour][key].weight(hour)
            for hour in ZT_HOURS
        )
        if any(value != 0.0 for value in weights):
            supported_keys.add(key)
        rms = math.sqrt(sum(value * value for value in weights) / len(weights))
        rows.append(
            {
                "edge_id": f"{key[0]}|||{key[1]}",
                "source": key[0],
                "target": key[1],
                "topology_score": rms,
                "selection_rms": rms,
                **{f"ZT{hour}": weights[index] for index, hour in enumerate(ZT_HOURS)},
            }
        )
    _write_axes(output_dir, source_axis, target_axis)
    _write_binary_adjacency(
        output_dir / "predicted_tf_by_tg_support.mtx",
        source_axis=source_axis,
        target_axis=target_axis,
        selected_keys=supported_keys,
        description="nonzero predicted weight at one or more of the six independently fitted ZTs",
    )
    assembled_path = output_dir / "prediction_weights_6zt.csv"
    write_csv(assembled_path, rows)
    output_files = sorted(path for path in output_dir.iterdir() if path.is_file())
    manifest = {
        "schema_version": "1.0",
        "artifact": "scheme2_six_independent_timepoint_networks",
        "method_id": method_id,
        "method_kind": "six_zt_signed",
        "cell_type": cell_type,
        "matrix_orientation": "rows=TF; columns=target gene",
        "zt_hours": list(ZT_HOURS),
        "selection_score": "six-ZT RMS of independently fitted signed weights",
        "n_candidate_edges": len(universe),
        "n_nonzero_weight_support_edges": len(supported_keys),
        "n_native_edges_by_zt": native_counts,
        "source_universe": str(universe_path.resolve()),
        "source_universe_sha256": sha256_file(universe_path),
        "timepoint_predictions": {
            f"ZT{hour}": {
                "path": str(prediction_paths[hour].resolve()),
                "sha256": sha256_file(prediction_paths[hour]),
                "n_edges_in_shared_universe": len(per_zt[hour]),
                "n_edges_outside_shared_universe": native_counts[f"ZT{hour}"] - len(per_zt[hour]),
            }
            for hour in ZT_HOURS
        },
        "target_axis": None if target_axis_path is None else str(target_axis_path.resolve()),
        "target_axis_sha256": (
            None if target_axis_path is None else sha256_file(target_axis_path)
        ),
        "files": {path.name: sha256_file(path) for path in output_files},
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _evaluate_scheme2_per_zt(
    *,
    universe_path: Path,
    prediction_path: Path,
    output_dir: Path,
    method_id: str,
    method_kind: str,
    cell_type: str,
    universe: Mapping[tuple[str, str], Scheme2TruthEdge],
    source_axis: Sequence[str],
    target_axis: Sequence[str],
    raw_predictions: Mapping[tuple[str, str], Scheme2Prediction],
    predictions: Mapping[tuple[str, str], Scheme2Prediction],
    target_axis_path: Path | None,
    sparsity: float,
) -> dict[str, Any]:
    """Evaluate six independently thresholded snapshot networks.

    Each ZT ranks its own native absolute weights.  This deliberately differs
    from global-RMS selection: an edge can be selected at only a subset of ZTs.
    """
    truth_keys = {key for key, edge in universe.items() if edge.is_true}
    n_true = len(truth_keys)
    signed_capable = method_kind in {
        "static_signed",
        "continuous_fourier",
        "six_zt_signed",
    }
    n_requested_edges = math.ceil(sparsity * len(universe))
    all_edge_rows: dict[tuple[str, str], list[float]] = {}
    per_point_rows: list[dict[str, Any]] = []
    per_zt_rows: list[dict[str, Any]] = []
    selection_records: list[dict[str, Any]] = []
    selected_by_hour: dict[int, set[tuple[str, str]]] = {}

    output_dir.mkdir(parents=True)
    _write_axes(output_dir, source_axis, target_axis)
    selection_root = output_dir / "selection_per_zt"
    selection_root.mkdir()
    for hour in ZT_HOURS:
        magnitude_by_key = {
            key: abs(prediction.weight(hour)) for key, prediction in predictions.items()
        }
        eligible_keys = {key for key, value in magnitude_by_key.items() if value > 0.0}
        ranked_keys = sorted(
            eligible_keys, key=lambda key: (-magnitude_by_key[key], key[0], key[1])
        )
        selected_keys = set(ranked_keys[:n_requested_edges])
        selected_by_hour[hour] = selected_keys
        intersection = sorted(selected_keys & truth_keys)
        union = selected_keys | truth_keys
        selected_dir = selection_root / f"ZT{hour:02d}"
        selected_dir.mkdir()
        write_csv(
            selected_dir / "selected_edges.csv",
            _selection_rows(
                selected_keys=ranked_keys[:n_requested_edges],
                predictions=predictions,
                universe=universe,
                magnitude_by_key=magnitude_by_key,
                zt=hour,
            ),
        )
        _write_binary_adjacency(
            selected_dir / "tf_by_tg_selected.mtx",
            source_axis=source_axis,
            target_axis=target_axis,
            selected_keys=selected_keys,
            description=f"selected predicted edge at ZT{hour}",
        )

        labels = [edge.is_true for edge in universe.values()]
        scores = [
            0.0 if key not in predictions else abs(predictions[key].weight(hour))
            for key in universe
        ]
        gt_denominator: dict[str, float] = {}
        prediction_denominator: dict[str, float] = {}
        for key, truth in universe.items():
            gt_denominator[truth.target] = gt_denominator.get(truth.target, 0.0) + abs(
                truth.weight(hour)
            )
            if key in selected_keys:
                prediction_denominator[truth.target] = prediction_denominator.get(
                    truth.target, 0.0
                ) + abs(predictions[key].weight(hour))

        differences: list[float] = []
        signed_differences: list[float] = []
        for key in intersection:
            truth = universe[key]
            prediction = predictions[key]
            gt_raw = truth.weight(hour)
            prediction_raw = prediction.weight(hour)
            gt_scale = gt_denominator[truth.target]
            prediction_scale = prediction_denominator[truth.target]
            gt_magnitude = 0.0 if gt_scale == 0.0 else abs(gt_raw) / gt_scale
            prediction_magnitude = (
                0.0 if prediction_scale == 0.0 else abs(prediction_raw) / prediction_scale
            )
            difference = prediction_magnitude - gt_magnitude
            differences.append(difference)
            all_edge_rows.setdefault(key, []).append(difference)
            row: dict[str, Any] = {
                "method_id": method_id,
                "cell_type": cell_type,
                "edge_id": f"{truth.source}|||{truth.target}",
                "source": truth.source,
                "target": truth.target,
                "ZT": hour,
                "gt_weight_raw": gt_raw,
                "prediction_weight_raw": prediction_raw,
                "gt_magnitude_target_l1": gt_magnitude,
                "prediction_magnitude_target_l1": prediction_magnitude,
                "magnitude_difference": difference,
                "magnitude_absolute_difference": abs(difference),
                "gt_signed_target_l1": "",
                "prediction_signed_target_l1": "",
                "signed_difference": "",
            }
            if signed_capable:
                gt_signed = 0.0 if gt_scale == 0.0 else gt_raw / gt_scale
                prediction_signed = (
                    0.0 if prediction_scale == 0.0 else prediction_raw / prediction_scale
                )
                signed_difference = prediction_signed - gt_signed
                signed_differences.append(signed_difference)
                row.update(
                    {
                        "gt_signed_target_l1": gt_signed,
                        "prediction_signed_target_l1": prediction_signed,
                        "signed_difference": signed_difference,
                    }
                )
            per_point_rows.append(row)
        metrics = _metric_set(differences) if differences else _null_metric_set()
        signed_metrics = (
            _metric_set(signed_differences)
            if signed_differences
            else _null_metric_set()
        )
        per_zt_rows.append(
            {
                "method_id": method_id,
                "cell_type": cell_type,
                "ZT": hour,
                "n_requested_edges": n_requested_edges,
                "n_eligible_nonzero_weight_edges": len(eligible_keys),
                "n_selected_edges": len(selected_keys),
                "n_intersection_edges": len(intersection),
                "gt_recall": len(intersection) / n_true,
                "prediction_precision": (
                    len(intersection) / len(selected_keys) if selected_keys else 0.0
                ),
                "jaccard": len(intersection) / len(union) if union else math.nan,
                "average_precision": average_precision(labels, scores),
                "auroc_context_only": roc_auc(labels, scores),
                **metrics,
                **{
                    f"signed_{name}": value for name, value in signed_metrics.items()
                },
            }
        )
        selection_records.append(
            {
                "ZT": hour,
                "n_requested_edges": n_requested_edges,
                "n_eligible_nonzero_weight_edges": len(eligible_keys),
                "n_selected_edges": len(selected_keys),
                "selected_cutoff_magnitude": (
                    magnitude_by_key[ranked_keys[n_requested_edges - 1]]
                    if len(ranked_keys) >= n_requested_edges
                    else None
                ),
                "first_excluded_magnitude": (
                    magnitude_by_key[ranked_keys[n_requested_edges]]
                    if len(ranked_keys) > n_requested_edges
                    else None
                ),
            }
        )

    per_edge_rows: list[dict[str, Any]] = []
    for key in sorted(all_edge_rows):
        values = all_edge_rows[key]
        metrics = _metric_set(values)
        prediction = predictions[key]
        per_edge_rows.append(
            {
                "method_id": method_id,
                "cell_type": cell_type,
                "edge_id": f"{key[0]}|||{key[1]}",
                "source": key[0],
                "target": key[1],
                "n_selected_zt": len(values),
                "topology_score": prediction.topology_score,
                "selection_rms": prediction.selection_magnitude(),
                **{f"magnitude_{name}": value for name, value in metrics.items()},
            }
        )

    macro = lambda field: _mean(float(row[field]) for row in per_zt_rows)
    valid_metric_rows = [row for row in per_zt_rows if row["n_intersection_edges"] > 0]
    macro_weight = lambda field: (
        _mean(float(row[field]) for row in valid_metric_rows) if valid_metric_rows else None
    )
    selected_edge_timepoints = sum(len(value) for value in selected_by_hour.values())
    intersection_edge_timepoints = sum(
        int(row["n_intersection_edges"]) for row in per_zt_rows
    )
    summary = {
        "schema_version": "4.0",
        "technical_status": "PASS",
        "scientific_status": (
            "EVALUATED" if intersection_edge_timepoints else "NOT_EVALUABLE_NO_INTERSECTION"
        ),
        "benchmark_scheme": SCHEME2_EVALUATION_ID,
        "method_id": method_id,
        "method_kind": method_kind,
        "cell_type": cell_type,
        "zt_hours": list(ZT_HOURS),
        "topology": {
            "evaluation_universe": "shared_candidate_skeleton_non_self",
            "n_universe_edges": len(universe),
            "n_gt_edges": n_true,
            "prevalence": n_true / len(universe),
            "per_zt": [
                {
                    "ZT": row["ZT"],
                    "average_precision": row["average_precision"],
                    "auroc_context_only": row["auroc_context_only"],
                }
                for row in per_zt_rows
            ],
            "macro_average_precision": macro("average_precision"),
            "macro_auroc_context_only": macro("auroc_context_only"),
        },
        "selection": {
            "policy": "per_zt",
            "rule": (
                "at each ZT, select the top ceil(sparsity * n_universe_edges) candidate "
                "edges by that ZT's absolute native edge weight; ties are broken by source "
                "then target in ascending lexical order"
            ),
            "sparsity": sparsity,
            "selection_scalar": "absolute predicted edge weight at the current ZT",
            "n_requested_edges_per_zt": n_requested_edges,
            "n_selected_edge_timepoints": selected_edge_timepoints,
            "n_unique_selected_edges": len(set().union(*selected_by_hour.values())),
            "per_zt": selection_records,
        },
        "intersection": {
            "selection_rule": "per-ZT selected sparse candidate edges intersected with skeleton-contained GT edges",
            "n_intersection_edge_timepoints": intersection_edge_timepoints,
            "n_unique_intersection_edges": len(all_edge_rows),
            "macro_gt_recall": macro("gt_recall"),
            "macro_prediction_precision": macro("prediction_precision"),
            "macro_jaccard": macro("jaccard"),
            "per_zt": [
                {
                    "ZT": row["ZT"],
                    "n_selected_edges": row["n_selected_edges"],
                    "n_eligible_nonzero_weight_edges": row["n_eligible_nonzero_weight_edges"],
                    "n_intersection_edges": row["n_intersection_edges"],
                    "gt_recall": row["gt_recall"],
                    "prediction_precision": row["prediction_precision"],
                    "jaccard": row["jaccard"],
                }
                for row in per_zt_rows
            ],
        },
        "weight_accuracy": {
            "scale": "absolute weight normalized to target-wise L1 sum at each ZT",
            "n_intersection_edge_timepoints": intersection_edge_timepoints,
            "n_unique_intersection_edges": len(all_edge_rows),
            "mean_per_zt_difference_sum": macro_weight("difference_sum"),
            "mean_per_zt_absolute_difference_sum": macro_weight(
                "absolute_difference_sum"
            ),
            "macro_mae": macro_weight("mae"),
            "macro_mse": macro_weight("mse"),
            "macro_medae": macro_weight("medae"),
            "macro_rmse": macro_weight("rmse"),
            "mean_edge_difference_sum": (
                _mean(float(row["magnitude_difference_sum"]) for row in per_edge_rows)
                if per_edge_rows
                else None
            ),
            "mean_edge_absolute_difference_sum": (
                _mean(
                    float(row["magnitude_absolute_difference_sum"])
                    for row in per_edge_rows
                )
                if per_edge_rows
                else None
            ),
            "mean_edge_mae": (
                _mean(float(row["magnitude_mae"]) for row in per_edge_rows)
                if per_edge_rows
                else None
            ),
            "mean_edge_mse": (
                _mean(float(row["magnitude_mse"]) for row in per_edge_rows)
                if per_edge_rows
                else None
            ),
            "mean_edge_medae": (
                _mean(float(row["magnitude_medae"]) for row in per_edge_rows)
                if per_edge_rows
                else None
            ),
            "mean_edge_rmse": (
                _mean(float(row["magnitude_rmse"]) for row in per_edge_rows)
                if per_edge_rows
                else None
            ),
        },
        "input_provenance": {
            "universe": str(universe_path.resolve()),
            "universe_sha256": sha256_file(universe_path),
            "prediction": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
            "target_axis": (
                None if target_axis_path is None else str(target_axis_path.resolve())
            ),
            "target_axis_sha256": (
                None if target_axis_path is None else sha256_file(target_axis_path)
            ),
            "n_prediction_edges_native": len(raw_predictions),
            "n_prediction_edges_in_shared_universe": len(predictions),
            "n_prediction_edges_outside_shared_universe": len(raw_predictions) - len(predictions),
        },
        "interpretation_limits": [
            "Per-ZT selection evaluates dynamic snapshot recovery; it is not interchangeable with global-RMS recovery.",
            "Unselected candidate edges are treated as zero for target-wise L1 normalization at that ZT.",
            "Raw native weights are retained only as descriptive values and are not cross-method comparable.",
            (
                "This method has signed quantitative weights."
                if signed_capable
                else "This method is unsigned; activation/repression accuracy is not evaluated."
            ),
        ],
    }
    write_csv(output_dir / "intersection_per_edge_metrics.csv", per_edge_rows)
    write_csv(output_dir / "intersection_per_zt_metrics.csv", per_zt_rows)
    write_csv(output_dir / "intersection_weights_6zt_long.csv", per_point_rows)
    write_json(output_dir / "summary.json", summary)
    output_files = sorted(
        path for path in output_dir.iterdir() if path.is_file()
    )
    write_json(
        output_dir / "manifest.json",
        {
            "schema_version": "1.0",
            "method_id": method_id,
            "cell_type": cell_type,
            "selection_policy": "per_zt",
            "zt_hours": list(ZT_HOURS),
            "files": {path.name: sha256_file(path) for path in output_files},
        },
    )
    return summary


def evaluate_scheme2(
    *,
    universe_path: Path,
    prediction_path: Path,
    output_dir: Path,
    method_id: str,
    method_kind: str,
    cell_type: str,
    scenario: str | None = None,
    seed: str | None = None,
    source_column: str | None = None,
    target_column: str | None = None,
    score_column: str | None = None,
    weight_column: str | None = None,
    target_axis_path: Path | None = None,
    sparsity: float = 0.01,
    selection_policy: str = "global_rms",
) -> dict[str, Any]:
    if output_dir.exists():
        raise Scheme2Error(f"output already exists: {output_dir}")
    if not method_id.strip():
        raise Scheme2Error("method_id must be non-empty")
    if not 0.0 < sparsity <= 1.0:
        raise Scheme2Error("sparsity must be in (0, 1]")
    if selection_policy not in SELECTION_POLICIES:
        raise Scheme2Error(
            f"selection_policy must be one of {list(SELECTION_POLICIES)}"
        )
    if selection_policy == "per_zt" and method_kind == "score_only":
        raise Scheme2Error(
            "per_zt selection requires a native six-ZT weight table; "
            "assemble independently fitted score-only outputs before evaluation"
        )
    target_filter = (
        None if target_axis_path is None else set(_read_name_axis(target_axis_path))
    )
    universe, source_axis, target_axis = _read_universe(
        universe_path,
        cell_type=cell_type,
        scenario=scenario,
        seed=seed,
        target_filter=target_filter,
    )
    raw_predictions = _read_predictions(
        prediction_path,
        method_kind=method_kind,
        source_column=source_column,
        target_column=target_column,
        score_column=score_column,
        weight_column=weight_column,
    )
    predictions = {key: value for key, value in raw_predictions.items() if key in universe}
    outside_count = len(raw_predictions) - len(predictions)
    if selection_policy == "per_zt":
        return _evaluate_scheme2_per_zt(
            universe_path=universe_path,
            prediction_path=prediction_path,
            output_dir=output_dir,
            method_id=method_id,
            method_kind=method_kind,
            cell_type=cell_type,
            universe=universe,
            source_axis=source_axis,
            target_axis=target_axis,
            raw_predictions=raw_predictions,
            predictions=predictions,
            target_axis_path=target_axis_path,
            sparsity=sparsity,
        )
    scores = {
        key: predictions[key].topology_score if key in predictions else 0.0
        for key in universe
    }
    labels = [edge.is_true for edge in universe.values()]
    ordered_scores = [scores[key] for key in universe]
    n_true = sum(labels)
    selection_magnitudes = {
        key: prediction.selection_magnitude()
        for key, prediction in predictions.items()
    }
    eligible_keys = {
        key for key, magnitude in selection_magnitudes.items() if magnitude > 0.0
    }
    n_requested_edges = math.ceil(sparsity * len(universe))
    ranked_eligible_keys = sorted(
        eligible_keys,
        key=lambda key: (-selection_magnitudes[key], key[0], key[1]),
    )
    selected_keys = set(ranked_eligible_keys[:n_requested_edges])
    truth_keys = {key for key, edge in universe.items() if edge.is_true}
    intersection = sorted(truth_keys & selected_keys)
    union = truth_keys | selected_keys

    gt_denominator: dict[str, list[float]] = {}
    prediction_denominator: dict[str, list[float]] = {}
    for key, truth in universe.items():
        gt_sum = gt_denominator.setdefault(truth.target, [0.0] * len(ZT_HOURS))
        pred_sum = prediction_denominator.setdefault(
            truth.target, [0.0] * len(ZT_HOURS)
        )
        prediction = predictions.get(key)
        for zt_index, hour in enumerate(ZT_HOURS):
            gt_sum[zt_index] += abs(truth.weight(hour))
            if prediction is not None and key in selected_keys:
                pred_sum[zt_index] += abs(prediction.weight(hour))

    per_edge_rows: list[dict[str, Any]] = []
    per_point_rows: list[dict[str, Any]] = []
    per_zt_difference: dict[int, list[float]] = {hour: [] for hour in ZT_HOURS}
    signed_capable = method_kind in {
        "static_signed",
        "continuous_fourier",
        "six_zt_signed",
    }
    for key in intersection:
        truth = universe[key]
        prediction = predictions[key]
        magnitude_differences: list[float] = []
        signed_differences: list[float] = []
        for zt_index, hour in enumerate(ZT_HOURS):
            gt_raw = truth.weight(hour)
            pred_raw = prediction.weight(hour)
            gt_scale = gt_denominator[truth.target][zt_index]
            pred_scale = prediction_denominator[truth.target][zt_index]
            gt_magnitude = 0.0 if gt_scale == 0.0 else abs(gt_raw) / gt_scale
            pred_magnitude = 0.0 if pred_scale == 0.0 else abs(pred_raw) / pred_scale
            difference = pred_magnitude - gt_magnitude
            magnitude_differences.append(difference)
            per_zt_difference[hour].append(difference)
            gt_signed = 0.0 if gt_scale == 0.0 else gt_raw / gt_scale
            pred_signed = 0.0 if pred_scale == 0.0 else pred_raw / pred_scale
            if signed_capable:
                signed_differences.append(pred_signed - gt_signed)
            per_point_rows.append(
                {
                    "method_id": method_id,
                    "cell_type": cell_type,
                    "edge_id": f"{truth.source}|||{truth.target}",
                    "source": truth.source,
                    "target": truth.target,
                    "ZT": hour,
                    "gt_weight_raw": gt_raw,
                    "prediction_weight_raw": pred_raw,
                    "gt_magnitude_target_l1": gt_magnitude,
                    "prediction_magnitude_target_l1": pred_magnitude,
                    "magnitude_difference": difference,
                    "magnitude_absolute_difference": abs(difference),
                    "gt_signed_target_l1": gt_signed if signed_capable else "",
                    "prediction_signed_target_l1": pred_signed if signed_capable else "",
                    "signed_difference": (
                        pred_signed - gt_signed if signed_capable else ""
                    ),
                }
            )
        magnitude_metrics = _metric_set(magnitude_differences)
        signed_metrics = _metric_set(signed_differences) if signed_capable else {}
        per_edge_rows.append(
            {
                "method_id": method_id,
                "cell_type": cell_type,
                "edge_id": f"{truth.source}|||{truth.target}",
                "source": truth.source,
                    "target": truth.target,
                    "topology_score": prediction.topology_score,
                    "selection_magnitude": selection_magnitudes[key],
                    **{f"magnitude_{name}": value for name, value in magnitude_metrics.items()},
                **{
                    f"signed_{name}": signed_metrics.get(name, "")
                    for name in (
                        "difference_sum",
                        "absolute_difference_sum",
                        "bias",
                        "mae",
                        "mse",
                        "medae",
                        "rmse",
                    )
                },
            }
        )

    per_zt_rows: list[dict[str, Any]] = []
    for hour in ZT_HOURS:
        values = per_zt_difference[hour]
        metrics = _metric_set(values) if values else {
            name: None
            for name in (
                "difference_sum",
                "absolute_difference_sum",
                "bias",
                "mae",
                "mse",
                "medae",
                "rmse",
            )
        }
        per_zt_rows.append(
            {
                "method_id": method_id,
                "cell_type": cell_type,
                "ZT": hour,
                "n_intersection_edges": len(values),
                **metrics,
            }
        )

    magnitude_names = (
        "difference_sum",
        "absolute_difference_sum",
        "bias",
        "mae",
        "mse",
        "medae",
        "rmse",
    )
    weight_summary: dict[str, Any] = {
        "scale": "absolute weight normalized to target-wise L1 sum at each ZT",
        "n_intersection_edges": len(intersection),
    }
    for name in magnitude_names:
        weight_summary[f"mean_edge_{name}"] = _mean(
            float(row[f"magnitude_{name}"]) for row in per_edge_rows
        ) if per_edge_rows else None
    if signed_capable:
        weight_summary["signed_supplement"] = {
            f"mean_edge_{name}": (
                _mean(float(row[f"signed_{name}"]) for row in per_edge_rows)
                if per_edge_rows
                else None
            )
            for name in magnitude_names
        }

    selection_scalar = {
        "score_only": "absolute topology score",
        "static_signed": "absolute signed static edge weight",
        "continuous_fourier": (
            "continuous-cycle RMS of the Fourier edge weight "
            "sqrt(beta0^2 + 0.5*(beta_cos^2 + beta_sin^2))"
        ),
        "six_zt": "RMS of the six supplied ZT edge weights",
        "six_zt_signed": "RMS of the six supplied signed ZT edge weights",
    }[method_kind]
    selected_rows = [
        {
            "edge_id": f"{key[0]}|||{key[1]}",
            "source": key[0],
            "target": key[1],
            "selection_magnitude": selection_magnitudes[key],
            "topology_score": predictions[key].topology_score,
            "is_true_edge": universe[key].is_true,
        }
        for key in ranked_eligible_keys[:n_requested_edges]
    ]
    selected_cutoff = (
        selection_magnitudes[ranked_eligible_keys[n_requested_edges - 1]]
        if len(ranked_eligible_keys) >= n_requested_edges
        else None
    )
    first_excluded_magnitude = (
        selection_magnitudes[ranked_eligible_keys[n_requested_edges]]
        if len(ranked_eligible_keys) > n_requested_edges
        else None
    )

    summary = {
        "schema_version": "4.0",
        "technical_status": "PASS",
        "scientific_status": "EVALUATED" if intersection else "NOT_EVALUABLE_NO_INTERSECTION",
        "benchmark_scheme": SCHEME2_EVALUATION_ID,
        "method_id": method_id,
        "method_kind": method_kind,
        "cell_type": cell_type,
        "zt_hours": list(ZT_HOURS),
        "topology": {
            "evaluation_universe": "shared_candidate_skeleton_non_self",
            "n_universe_edges": len(universe),
            "n_gt_edges": n_true,
            "prevalence": n_true / len(universe),
            "average_precision": average_precision(labels, ordered_scores),
            "auroc_context_only": roc_auc(labels, ordered_scores),
        },
        "selection": {
            "policy": "global_rms",
            "rule": (
                "global top ceil(sparsity * n_universe_edges) candidate edges ranked "
                "by method-specific absolute edge-weight magnitude; ties are broken by "
                "source then target in ascending lexical order"
            ),
            "sparsity": sparsity,
            "n_requested_edges": n_requested_edges,
            "n_eligible_nonzero_weight_edges": len(eligible_keys),
            "n_selected_edges": len(selected_keys),
            "n_unselected_or_zero_weight_candidate_edges": len(universe) - len(selected_keys),
            "selection_scalar": selection_scalar,
            "selected_cutoff_magnitude": selected_cutoff,
            "first_excluded_magnitude": first_excluded_magnitude,
        },
        "intersection": {
            "selection_rule": (
                "selected sparse candidate edges intersected with skeleton-contained GT edges; "
                "unselected and zero-weight candidate edges are excluded"
            ),
            "n_selected_edges": len(selected_keys),
            "n_eligible_nonzero_weight_edges": len(eligible_keys),
            "n_unselected_or_zero_weight_candidate_edges": len(universe) - len(selected_keys),
            "n_intersection_edges": len(intersection),
            "gt_recall": len(intersection) / n_true,
            "prediction_precision": (
                len(intersection) / len(selected_keys) if selected_keys else 0.0
            ),
            "jaccard": len(intersection) / len(union) if union else math.nan,
        },
        "weight_accuracy": weight_summary,
        "input_provenance": {
            "universe": str(universe_path.resolve()),
            "universe_sha256": sha256_file(universe_path),
            "prediction": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
            "target_axis": (
                None if target_axis_path is None else str(target_axis_path.resolve())
            ),
            "target_axis_sha256": (
                None if target_axis_path is None else sha256_file(target_axis_path)
            ),
            "n_prediction_edges_native": len(raw_predictions),
            "n_prediction_edges_in_shared_universe": len(predictions),
            "n_prediction_edges_outside_shared_universe": outside_count,
        },
        "interpretation_limits": [
            "Intersection-only weight error is conditional on edge recovery and is not a topology metric.",
            "Unselected candidate edges are treated as zero for sparse-network weight normalization.",
            "Raw native weights are retained only as descriptive values and are not cross-method comparable.",
            (
                "This method has signed quantitative weights."
                if signed_capable
                else "This method is unsigned; activation/repression accuracy is not evaluated."
            ),
        ],
    }
    output_dir.mkdir(parents=True)
    _write_axes(output_dir, source_axis, target_axis)
    _write_binary_adjacency(
        output_dir / "tf_by_tg_selected.mtx",
        source_axis=source_axis,
        target_axis=target_axis,
        selected_keys=selected_keys,
        description="globally selected predicted edge",
    )
    write_csv(output_dir / "selected_edges.csv", selected_rows)
    write_csv(output_dir / "intersection_per_edge_metrics.csv", per_edge_rows)
    write_csv(output_dir / "intersection_per_zt_metrics.csv", per_zt_rows)
    write_csv(output_dir / "intersection_weights_6zt_long.csv", per_point_rows)
    write_json(output_dir / "summary.json", summary)
    output_files = sorted(path for path in output_dir.iterdir() if path.is_file())
    write_json(
        output_dir / "manifest.json",
        {
            "schema_version": "1.0",
            "method_id": method_id,
            "cell_type": cell_type,
            "selection_policy": "global_rms",
            "zt_hours": list(ZT_HOURS),
            "files": {path.name: sha256_file(path) for path in output_files},
        },
    )
    return summary


def compare_scheme2_summaries(
    *, summary_paths: Sequence[Path], output_dir: Path
) -> dict[str, Any]:
    if output_dir.exists():
        raise Scheme2Error(f"output already exists: {output_dir}")
    if len(summary_paths) < 2:
        raise Scheme2Error("comparison requires at least two summaries")
    summaries = []
    for path in summary_paths:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if value.get("benchmark_scheme") != SCHEME2_EVALUATION_ID:
            raise Scheme2Error(f"not a Scheme 2 summary: {path}")
        summaries.append((path, value))
    cell_types = {value["cell_type"] for _, value in summaries}
    universe_hashes = {
        value["input_provenance"]["universe_sha256"] for _, value in summaries
    }
    target_axis_hashes = {
        value["input_provenance"].get("target_axis_sha256") for _, value in summaries
    }
    selection_sparsities = {float(value["selection"]["sparsity"]) for _, value in summaries}
    selection_policies = {value["selection"].get("policy", "global_rms") for _, value in summaries}
    if (
        len(cell_types) != 1
        or len(universe_hashes) != 1
        or len(target_axis_hashes) != 1
        or len(selection_sparsities) != 1
        or len(selection_policies) != 1
    ):
        raise Scheme2Error(
            "comparison summaries must share cell type, GT universe hash, target axis, sparsity, and selection policy"
        )
    rows: list[dict[str, Any]] = []
    for path, value in summaries:
        topology = value["topology"]
        intersection = value["intersection"]
        weight = value["weight_accuracy"]
        selection = value["selection"]
        policy = selection.get("policy", "global_rms")
        if policy == "global_rms":
            topology_ap = topology["average_precision"]
            topology_auroc = topology["auroc_context_only"]
            n_selected = intersection["n_selected_edges"]
            n_eligible = intersection["n_eligible_nonzero_weight_edges"]
            n_intersection = intersection["n_intersection_edges"]
            gt_recall = intersection["gt_recall"]
            prediction_precision = intersection["prediction_precision"]
            jaccard = intersection["jaccard"]
        else:
            topology_ap = topology["macro_average_precision"]
            topology_auroc = topology["macro_auroc_context_only"]
            n_selected = selection["n_selected_edge_timepoints"]
            n_eligible = sum(
                int(item["n_eligible_nonzero_weight_edges"])
                for item in selection["per_zt"]
            )
            n_intersection = intersection["n_intersection_edge_timepoints"]
            gt_recall = intersection["macro_gt_recall"]
            prediction_precision = intersection["macro_prediction_precision"]
            jaccard = intersection["macro_jaccard"]
        mean_edge_bias = (
            weight["mean_edge_bias"] if policy == "global_rms" else None
        )
        rows.append(
            {
                "method_id": value["method_id"],
                "method_kind": value["method_kind"],
                "cell_type": value["cell_type"],
                "selection_policy": policy,
                "topology_average_precision": topology_ap,
                "topology_auroc_context_only": topology_auroc,
                "n_gt_edges": topology["n_gt_edges"],
                "selection_sparsity": selection["sparsity"],
                "n_selected_edges_or_edge_timepoints": n_selected,
                "n_eligible_nonzero_weight_edges_or_edge_timepoints": n_eligible,
                "n_intersection_edges_or_edge_timepoints": n_intersection,
                "gt_recall": gt_recall,
                "prediction_precision": prediction_precision,
                "jaccard": jaccard,
                "mean_edge_difference_sum": weight["mean_edge_difference_sum"],
                "mean_edge_absolute_difference_sum": weight[
                    "mean_edge_absolute_difference_sum"
                ],
                "mean_edge_bias": mean_edge_bias,
                "mean_edge_mae": weight["mean_edge_mae"],
                "mean_edge_mse": weight["mean_edge_mse"],
                "mean_edge_medae": weight["mean_edge_medae"],
                "mean_edge_rmse": weight["mean_edge_rmse"],
                "summary_path": str(path.resolve()),
                "summary_sha256": sha256_file(path),
            }
        )
    output_dir.mkdir(parents=True)
    write_csv(output_dir / "comparison.csv", rows)
    result = {
        "schema_version": "4.0",
        "benchmark_scheme": SCHEME2_EVALUATION_ID,
        "cell_type": next(iter(cell_types)),
        "universe_sha256": next(iter(universe_hashes)),
        "target_axis_sha256": next(iter(target_axis_hashes)),
        "selection_sparsity": next(iter(selection_sparsities)),
        "selection_policy": next(iter(selection_policies)),
        "n_methods": len(rows),
        "ranking_rules": {
            "topology": "higher average precision is better",
            "conditional_weight": "lower target-L1 magnitude error is better",
            "composite_rank": "not computed",
        },
        "methods": rows,
    }
    write_json(output_dir / "comparison.json", result)
    return result
