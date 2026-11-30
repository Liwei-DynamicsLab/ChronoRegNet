"""Evaluate Scheme 2 V3.2 high-confidence six-ZT dynamic fidelity.

The evaluator is postprocessing-only. It fixes each method/cell-type edge set
from a registered Global Top1% ranking, intersects it with frozen GT-positive
edges, and follows those same edges at all six registered ZTs. It never fits a
model, changes GT, derives an unregistered surrogate Global score, or
overwrites an existing output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


ZT_HOURS = (0, 4, 8, 12, 16, 20)
TOP_FRACTION = 0.01
ZERO_TOLERANCE = 1e-12
FISHER_CLIP = 1.0 - 1e-15
AVAILABILITY = ("evaluate", "na")


class DynamicFidelityError(RuntimeError):
    pass


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise DynamicFidelityError(f"refusing to write an empty table: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _truthy(value: str | None, *, default: bool = True) -> bool:
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise DynamicFidelityError(f"invalid Boolean value: {value!r}")


def _require_columns(
    fieldnames: Iterable[str] | None, required: set[str], path: Path
) -> None:
    missing = sorted(required - set(fieldnames or ()))
    if missing:
        raise DynamicFidelityError(f"{path} lacks required columns: {missing}")


def _edge(source: str, target: str, *, path: Path) -> tuple[str, str]:
    key = (source.strip(), target.strip())
    if not key[0] or not key[1] or key[0] == key[1]:
        raise DynamicFidelityError(f"invalid edge in {path}: {key!r}")
    return key


def _number(value: str | None, *, field: str, path: Path) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise DynamicFidelityError(f"invalid numeric field {field!r} in {path}") from error
    if not math.isfinite(number):
        raise DynamicFidelityError(f"non-finite field {field!r} in {path}")
    return number


def _read_universe(
    path: Path, *, cell_type: str, scenario: str, seed: str
) -> dict[tuple[str, str], bool]:
    if not path.is_file():
        raise DynamicFidelityError(f"missing universe: {path}")
    rows: dict[tuple[str, str], bool] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(
            reader.fieldnames,
            {"cell_type", "scenario", "seed", "regulator", "target", "is_true_edge"},
            path,
        )
        for row in reader:
            if (
                row["cell_type"].strip() != cell_type
                or row["scenario"].strip() != scenario
                or row["seed"].strip() != seed
            ):
                continue
            if not _truthy(row.get("is_candidate"), default=True):
                continue
            if not _truthy(row.get("is_primary_evaluation_universe"), default=True):
                continue
            key = _edge(row["regulator"], row["target"], path=path)
            if key in rows:
                raise DynamicFidelityError(f"duplicate universe edge: {key[0]}->{key[1]}")
            rows[key] = _truthy(row["is_true_edge"], default=False)
    if not rows:
        raise DynamicFidelityError(
            f"universe selected zero edges for {cell_type}/{scenario}/seed={seed}"
        )
    return rows


def _read_gt(
    root: Path,
    *,
    cell_type: str,
    expected_true_edges: set[tuple[str, str]],
) -> dict[tuple[str, str], tuple[float, float, float]]:
    path = root / cell_type / "gt_edges.csv"
    if not path.is_file():
        raise DynamicFidelityError(f"missing GT coefficients: {path}")
    rows: dict[tuple[str, str], tuple[float, float, float]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(
            reader.fieldnames,
            {"source", "target", "beta0_gt", "beta_cos_gt", "beta_sin_gt"},
            path,
        )
        for row in reader:
            key = _edge(row["source"], row["target"], path=path)
            if key in rows:
                raise DynamicFidelityError(f"duplicate GT edge: {key[0]}->{key[1]}")
            rows[key] = (
                _number(row["beta0_gt"], field="beta0_gt", path=path),
                _number(row["beta_cos_gt"], field="beta_cos_gt", path=path),
                _number(row["beta_sin_gt"], field="beta_sin_gt", path=path),
            )
    if set(rows) != expected_true_edges:
        raise DynamicFidelityError(
            "GT coefficients do not exactly match universe true edges: "
            f"missing={len(expected_true_edges - set(rows))}, "
            f"unexpected={len(set(rows) - expected_true_edges)}"
        )
    return rows


def _read_global_scores(
    path: Path,
    *,
    universe: set[tuple[str, str]],
    source_column: str,
    target_column: str,
    score_column: str,
) -> tuple[dict[tuple[str, str], float], int]:
    if not path.is_file():
        raise DynamicFidelityError(f"missing Global prediction: {path}")
    scores: dict[tuple[str, str], float] = {}
    outside = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(
            reader.fieldnames,
            {source_column, target_column, score_column},
            path,
        )
        for row in reader:
            key = _edge(row[source_column], row[target_column], path=path)
            if key not in universe:
                outside += 1
                continue
            if key in scores:
                raise DynamicFidelityError(
                    f"duplicate Global prediction: {key[0]}->{key[1]}"
                )
            scores[key] = _number(row[score_column], field=score_column, path=path)
    if not scores:
        raise DynamicFidelityError(f"Global prediction has no in-universe rows: {path}")
    return scores, outside


def _read_trajectories(
    path: Path,
    *,
    universe: set[tuple[str, str]],
    source_column: str,
    target_column: str,
) -> tuple[dict[tuple[str, str], tuple[float, ...]], int]:
    if not path.is_file():
        raise DynamicFidelityError(f"missing six-ZT trajectory prediction: {path}")
    trajectories: dict[tuple[str, str], tuple[float, ...]] = {}
    outside = 0
    zt_fields = {f"ZT{hour}" for hour in ZT_HOURS}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(
            reader.fieldnames,
            {source_column, target_column, *zt_fields},
            path,
        )
        for row in reader:
            key = _edge(row[source_column], row[target_column], path=path)
            if key not in universe:
                outside += 1
                continue
            if key in trajectories:
                raise DynamicFidelityError(
                    f"duplicate trajectory prediction: {key[0]}->{key[1]}"
                )
            trajectories[key] = tuple(
                _number(row[f"ZT{hour}"], field=f"ZT{hour}", path=path)
                for hour in ZT_HOURS
            )
    if not trajectories:
        raise DynamicFidelityError(f"trajectory prediction has no in-universe rows: {path}")
    return trajectories, outside


def _select_global_top_one_percent(
    universe: Sequence[tuple[str, str]],
    scores: dict[tuple[str, str], float],
) -> tuple[list[tuple[str, str]], int, int]:
    requested = math.ceil(TOP_FRACTION * len(universe))
    eligible = [edge for edge in universe if abs(scores.get(edge, 0.0)) > 0.0]
    eligible.sort(key=lambda edge: (-abs(scores.get(edge, 0.0)), edge[0], edge[1]))
    return eligible[:requested], requested, len(eligible)


def _phase_radians(hour: float) -> float:
    return 2.0 * math.pi * hour / 24.0


def fourier_weight(coefficients: Sequence[float], hour: float) -> float:
    beta0, beta_cos, beta_sin = coefficients
    theta = _phase_radians(hour)
    return beta0 + beta_cos * math.cos(theta) + beta_sin * math.sin(theta)


def harmonic_projection(
    values: Sequence[float], hours: Sequence[float] = ZT_HOURS
) -> tuple[float, float, float]:
    if len(values) != len(hours) or not values:
        raise DynamicFidelityError(
            "harmonic projection requires equal non-empty values and hours"
        )
    count = float(len(values))
    beta0 = math.fsum(values) / count
    beta_cos = 2.0 * math.fsum(
        value * math.cos(_phase_radians(hour))
        for value, hour in zip(values, hours)
    ) / count
    beta_sin = 2.0 * math.fsum(
        value * math.sin(_phase_radians(hour))
        for value, hour in zip(values, hours)
    ) / count
    return beta0, beta_cos, beta_sin


def harmonic_amplitude(coefficients: Sequence[float]) -> float:
    return math.hypot(coefficients[1], coefficients[2])


def peak_hour(coefficients: Sequence[float]) -> float | None:
    if harmonic_amplitude(coefficients) <= ZERO_TOLERANCE:
        return None
    return (
        24.0 * math.atan2(coefficients[2], coefficients[1]) / (2.0 * math.pi)
    ) % 24.0


def circular_distance_hours(left: float, right: float) -> float:
    difference = abs((left - right) % 24.0)
    return min(difference, 24.0 - difference)


def _is_flat(values: Sequence[float]) -> bool:
    return max(values) - min(values) <= 2.0 * ZERO_TOLERANCE


def pearson(values_x: Sequence[float], values_y: Sequence[float]) -> float | None:
    if len(values_x) != len(values_y) or len(values_x) < 2:
        raise DynamicFidelityError("Pearson correlation requires equal profiles")
    mean_x = math.fsum(values_x) / len(values_x)
    mean_y = math.fsum(values_y) / len(values_y)
    centered_x = [value - mean_x for value in values_x]
    centered_y = [value - mean_y for value in values_y]
    denominator = math.sqrt(
        math.fsum(value * value for value in centered_x)
        * math.fsum(value * value for value in centered_y)
    )
    if denominator <= ZERO_TOLERANCE:
        return None
    return max(
        -1.0,
        min(
            1.0,
            math.fsum(left * right for left, right in zip(centered_x, centered_y))
            / denominator,
        ),
    )


def _sign(value: float) -> int:
    if abs(value) <= ZERO_TOLERANCE:
        return 0
    return 1 if value > 0.0 else -1


def _mean(values: Sequence[float]) -> float | None:
    return None if not values else math.fsum(values) / len(values)


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _fisher_mean(correlations: Sequence[float]) -> float | None:
    if not correlations:
        return None
    transformed = [
        math.atanh(max(-FISHER_CLIP, min(FISHER_CLIP, value)))
        for value in correlations
    ]
    return math.tanh(math.fsum(transformed) / len(transformed))


def _evaluate_edges(
    *,
    method_id: str,
    cell_type: str,
    universe: dict[tuple[str, str], bool],
    gt_coefficients: dict[tuple[str, str], tuple[float, float, float]],
    global_scores: dict[tuple[str, str], float],
    trajectories: dict[tuple[str, str], tuple[float, ...]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected, requested, eligible = _select_global_top_one_percent(
        list(universe), global_scores
    )
    selected_hits = [edge for edge in selected if universe[edge]]
    rows: list[dict[str, Any]] = []
    correlations: list[float] = []
    phase_errors: list[float] = []
    amplitude_errors: list[float] = []
    sign_correct = 0
    sign_total = 0
    flat_predictions = 0
    zero_first_harmonic_predictions = 0
    flat_gt_profiles = 0
    missing_trajectory_edges = 0

    for source, target in selected_hits:
        edge = (source, target)
        gt_coeff = gt_coefficients[edge]
        gt_profile = tuple(fourier_weight(gt_coeff, hour) for hour in ZT_HOURS)
        if edge not in trajectories:
            missing_trajectory_edges += 1
        predicted_profile = trajectories.get(edge, (0.0,) * len(ZT_HOURS))
        predicted_coeff = harmonic_projection(predicted_profile)
        predicted_flat = _is_flat(predicted_profile)
        gt_flat = _is_flat(gt_profile)
        if predicted_flat:
            flat_predictions += 1
        if gt_flat:
            flat_gt_profiles += 1

        correlation: float | None
        if gt_flat:
            correlation = None
        elif predicted_flat:
            correlation = 0.0
        else:
            correlation = pearson(predicted_profile, gt_profile)
        if correlation is not None:
            correlations.append(correlation)

        gt_phase = peak_hour(gt_coeff)
        predicted_phase = peak_hour(predicted_coeff)
        phase_error: float | None
        if gt_phase is None:
            phase_error = None
        elif predicted_flat or predicted_phase is None:
            phase_error = 12.0
            if not predicted_flat and predicted_phase is None:
                zero_first_harmonic_predictions += 1
        else:
            phase_error = circular_distance_hours(predicted_phase, gt_phase)
        if phase_error is not None:
            phase_errors.append(phase_error)

        gt_amplitude = harmonic_amplitude(gt_coeff)
        predicted_amplitude = harmonic_amplitude(predicted_coeff)
        amplitude_error = abs(predicted_amplitude - gt_amplitude)
        amplitude_errors.append(amplitude_error)

        edge_sign_correct = 0
        for predicted, truth in zip(predicted_profile, gt_profile):
            match = int(_sign(predicted) == _sign(truth))
            edge_sign_correct += match
            sign_correct += match
            sign_total += 1

        row: dict[str, Any] = {
            "method_id": method_id,
            "cell_type": cell_type,
            "source": source,
            "target": target,
            "global_score": global_scores.get(edge, 0.0),
            "profile_correlation": correlation,
            "predicted_acrophase_hours": predicted_phase,
            "gt_acrophase_hours": gt_phase,
            "circular_acrophase_error_hours": phase_error,
            "predicted_amplitude": predicted_amplitude,
            "gt_amplitude": gt_amplitude,
            "amplitude_absolute_error": amplitude_error,
            "sign_concordance": edge_sign_correct / len(ZT_HOURS),
            "predicted_flat": predicted_flat,
            "gt_flat": gt_flat,
            "trajectory_missing_zero_filled": edge not in trajectories,
        }
        for hour, predicted, truth in zip(ZT_HOURS, predicted_profile, gt_profile):
            row[f"predicted_ZT{hour}"] = predicted
            row[f"gt_ZT{hour}"] = truth
        rows.append(row)

    summary = {
        "method_id": method_id,
        "cell_type": cell_type,
        "scientific_availability": "AVAILABLE" if selected_hits else "NO_GLOBAL_TOP1_GT_HITS",
        "n_universe_edges": len(universe),
        "n_gt_positive_edges": sum(universe.values()),
        "global_top1_fraction": TOP_FRACTION,
        "n_global_requested": requested,
        "n_global_eligible_nonzero": eligible,
        "n_global_selected": len(selected),
        "n_global_selection_shortfall": requested - len(selected),
        "n_H_global_top1_intersect_gt_positive": len(selected_hits),
        "six_zt_profile_correlation_fisher_z_mean": _fisher_mean(correlations),
        "six_zt_profile_correlation_median": _median(correlations),
        "n_profile_correlation_edges": len(correlations),
        "circular_acrophase_error_mean_hours": _mean(phase_errors),
        "circular_acrophase_error_median_hours": _median(phase_errors),
        "n_acrophase_edges": len(phase_errors),
        "amplitude_mae": _mean(amplitude_errors),
        "n_amplitude_edges": len(amplitude_errors),
        "sign_concordance": None if sign_total == 0 else sign_correct / sign_total,
        "n_sign_concordant_observations": sign_correct,
        "n_sign_observations": sign_total,
        "flat_prediction_count": flat_predictions,
        "zero_first_harmonic_nonflat_prediction_count": zero_first_harmonic_predictions,
        "flat_gt_profile_count": flat_gt_profiles,
        "missing_trajectory_edge_count_in_H": missing_trajectory_edges,
        "zero_tolerance": ZERO_TOLERANCE,
    }
    return rows, summary


def _read_color_files(
    palette_path: Path, method_colors_path: Path, method_id: str
) -> tuple[dict[str, Any], dict[str, Any], str]:
    palette = json.loads(palette_path.read_text(encoding="utf-8"))
    method_colors = json.loads(method_colors_path.read_text(encoding="utf-8"))
    if not isinstance(palette, dict) or "palette_version" not in palette:
        raise DynamicFidelityError(f"invalid palette: {palette_path}")
    registered = method_colors.get("methods") if isinstance(method_colors, dict) else None
    if not isinstance(registered, dict) or method_id not in registered:
        raise DynamicFidelityError(
            f"method color is not registered for {method_id}: {method_colors_path}"
        )
    return palette, method_colors, str(registered[method_id])


def _histogram_or_note(axis: Any, values: Sequence[float], *, color: str, note: str) -> None:
    if values:
        axis.hist(values, bins=min(20, max(5, math.ceil(math.sqrt(len(values))))), color=color,
                  edgecolor="white", linewidth=0.4)
    else:
        axis.text(0.5, 0.5, note, ha="center", va="center", transform=axis.transAxes)
    axis.set_ylim(bottom=0.0)


def _plot_checkpoint(
    rows: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    *,
    color: str,
    output: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise DynamicFidelityError("matplotlib is required for the checkpoint figure") from error

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.7,
        "svg.fonttype": "none",
    })
    if summary["scientific_availability"] == "NA":
        figure, axis = plt.subplots(figsize=(7.2, 2.8), layout="constrained", facecolor="white")
        axis.set_facecolor("white")
        axis.axis("off")
        axis.text(0.5, 0.62, "Dynamic fidelity: NA", ha="center", va="center", fontsize=12)
        axis.text(
            0.5,
            0.38,
            str(summary["na_reason"]),
            ha="center",
            va="center",
            fontsize=8,
            wrap=True,
        )
    else:
        figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), layout="constrained", facecolor="white")
        correlations = [float(row["profile_correlation"]) for row in rows if row["profile_correlation"] is not None]
        phase_errors = [float(row["circular_acrophase_error_hours"]) for row in rows if row["circular_acrophase_error_hours"] is not None]
        amplitude_errors = [float(row["amplitude_absolute_error"]) for row in rows]
        sign_values = [float(row["sign_concordance"]) for row in rows]
        specs = (
            (axes[0, 0], correlations, "Profile correlation (r)", (-1.0, 1.0), 0.0),
            (axes[0, 1], phase_errors, "Circular acrophase error (h)", (0.0, 12.0), 0.0),
            (axes[1, 0], amplitude_errors, "Absolute amplitude error", (0.0, None), 0.0),
            (axes[1, 1], sign_values, "Edge sign concordance", (0.0, 1.0), None),
        )
        for axis, values, xlabel, limits, reference in specs:
            axis.set_facecolor("white")
            _histogram_or_note(axis, values, color=color, note="No evaluable edges")
            if limits is not None:
                axis.set_xlim(*limits)
            if reference is not None:
                axis.axvline(reference, color="#5C5C5C", linewidth=0.8, linestyle="--")
            axis.set_xlabel(xlabel)
            axis.set_ylabel("Edges")
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.tick_params(direction="out")
        axes[0, 0].axvline(
            summary["six_zt_profile_correlation_fisher_z_mean"] or 0.0,
            color="#FBB03B", linewidth=1.0, linestyle=":"
        )
        if summary["circular_acrophase_error_mean_hours"] is not None:
            axes[0, 1].axvline(
                summary["circular_acrophase_error_mean_hours"],
                color="#FBB03B", linewidth=1.0, linestyle=":"
            )
        if summary["amplitude_mae"] is not None:
            axes[1, 0].axvline(
                summary["amplitude_mae"], color="#FBB03B", linewidth=1.0, linestyle=":"
            )
        if summary["sign_concordance"] is not None:
            axes[1, 1].axvline(
                summary["sign_concordance"], color="#FBB03B", linewidth=1.0, linestyle=":"
            )
        figure.suptitle(
            f"{summary['method_id']} · {summary['cell_type']} · Global Top1% GT-hit edges "
            f"(n={summary['n_H_global_top1_intersect_gt_positive']})",
            fontsize=9,
        )
    figure.savefig(output / "checkpoint_figure.svg", facecolor="white")
    figure.savefig(output / "checkpoint_figure.pdf", facecolor="white")
    figure.savefig(output / "checkpoint_figure.png", dpi=300, facecolor="white")
    plt.close(figure)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Compute V3.2 Global-Top1%-anchored six-ZT dynamic fidelity."
    )
    result.add_argument("--availability", choices=AVAILABILITY, required=True)
    result.add_argument("--method-id", required=True)
    result.add_argument("--cell-type", required=True)
    result.add_argument("--palette", type=Path, required=True)
    result.add_argument("--method-colors", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--na-reason")
    result.add_argument("--universe", type=Path)
    result.add_argument("--gt-root", type=Path)
    result.add_argument("--global-prediction", type=Path)
    result.add_argument("--trajectory-prediction", type=Path)
    result.add_argument("--scenario")
    result.add_argument("--seed")
    result.add_argument("--global-source-column", default="source")
    result.add_argument("--global-target-column", default="target")
    result.add_argument("--global-score-column", default="score")
    result.add_argument("--trajectory-source-column", default="source")
    result.add_argument("--trajectory-target-column", default="target")
    return result


def _require_evaluation_arguments(args: argparse.Namespace) -> None:
    required = {
        "universe": args.universe,
        "gt root": args.gt_root,
        "Global prediction": args.global_prediction,
        "trajectory prediction": args.trajectory_prediction,
        "scenario": args.scenario,
        "seed": args.seed,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise DynamicFidelityError(
            f"availability=evaluate requires: {', '.join(missing)}"
        )


def _run(args: argparse.Namespace) -> int:
    for path, label in ((args.palette, "palette"), (args.method_colors, "method colors")):
        if not path.is_file():
            raise DynamicFidelityError(f"missing {label}: {path}")
    if args.output.exists():
        raise DynamicFidelityError(f"refusing to overwrite output: {args.output}")
    if args.availability == "na" and not (args.na_reason or "").strip():
        raise DynamicFidelityError("availability=na requires --na-reason")
    if args.availability == "evaluate":
        _require_evaluation_arguments(args)

    palette, method_colors, method_color = _read_color_files(
        args.palette, args.method_colors, args.method_id
    )
    args.output.mkdir(parents=True)
    visualization = args.output / "visualization"
    visualization.mkdir()
    input_paths: list[Path] = [args.palette, args.method_colors]

    if args.availability == "na":
        rows = [{
            "method_id": args.method_id,
            "cell_type": args.cell_type,
            "scientific_availability": "NA",
            "na_reason": args.na_reason,
        }]
        summary: dict[str, Any] = dict(rows[0])
    else:
        assert args.universe is not None
        assert args.gt_root is not None
        assert args.global_prediction is not None
        assert args.trajectory_prediction is not None
        universe = _read_universe(
            args.universe,
            cell_type=args.cell_type,
            scenario=str(args.scenario),
            seed=str(args.seed),
        )
        gt = _read_gt(
            args.gt_root,
            cell_type=args.cell_type,
            expected_true_edges={edge for edge, truth in universe.items() if truth},
        )
        global_scores, global_outside = _read_global_scores(
            args.global_prediction,
            universe=set(universe),
            source_column=args.global_source_column,
            target_column=args.global_target_column,
            score_column=args.global_score_column,
        )
        trajectories, trajectory_outside = _read_trajectories(
            args.trajectory_prediction,
            universe=set(universe),
            source_column=args.trajectory_source_column,
            target_column=args.trajectory_target_column,
        )
        rows, summary = _evaluate_edges(
            method_id=args.method_id,
            cell_type=args.cell_type,
            universe=universe,
            gt_coefficients=gt,
            global_scores=global_scores,
            trajectories=trajectories,
        )
        summary.update(
            n_global_prediction_rows_in_universe=len(global_scores),
            n_global_prediction_rows_outside_universe=global_outside,
            n_trajectory_rows_in_universe=len(trajectories),
            n_trajectory_rows_outside_universe=trajectory_outside,
            n_missing_global_prediction_rows=len(universe) - len(global_scores),
            n_missing_trajectory_prediction_rows=len(universe) - len(trajectories),
        )
        input_paths.extend(
            (args.universe, args.gt_root / args.cell_type / "gt_edges.csv",
             args.global_prediction, args.trajectory_prediction)
        )

    source_rows = rows or [{
        "method_id": args.method_id,
        "cell_type": args.cell_type,
        "scientific_availability": summary["scientific_availability"],
        "na_reason": summary.get("na_reason", "Global Top1% contained no GT-positive edge"),
    }]
    _write_csv(args.output / "dynamic_fidelity_summary.csv", [summary])
    _write_csv(args.output / "dynamic_fidelity_edge_level.csv", source_rows)
    _write_csv(visualization / "source_data.csv", source_rows)
    _plot_checkpoint(rows, summary, color=method_color, output=visualization)

    input_hashes = {str(path.resolve()): _sha256(path) for path in input_paths}
    figure_manifest = {
        "schema_version": "1.0",
        "stage": "Scheme 2 formal V3.2 high-confidence dynamic fidelity",
        "scientific_claim": (
            "Six-ZT trajectory fidelity is evaluated on a fixed, method-specific "
            "Global Top1% intersect GT-positive edge set."
        ),
        "decision_supported": (
            "Technical completeness or a prespecified scientific NA; attended "
            "manual review remains required."
        ),
        "stage_decision": "PENDING_MANUAL_REVIEW",
        "authorized_next_stage": None,
        "manual_review_status": "PENDING",
        "image_model_used": False,
        "palette_version": palette["palette_version"],
        "method_palette_version": method_colors.get("palette_version"),
        "parameters": {
            "global_top_fraction": TOP_FRACTION,
            "zt_hours": list(ZT_HOURS),
            "zero_tolerance": ZERO_TOLERANCE,
            "flat_prediction_profile_correlation": 0.0,
            "flat_prediction_acrophase_error_hours": 12.0,
            "availability": args.availability,
        },
        "input_hashes": input_hashes,
        "seeds": {"benchmark": args.seed},
        "plotting_code": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__)),
        },
        "source_data": "source_data.csv",
        "panels": (["Scientific availability note"] if args.availability == "na" else [
            "Profile correlation", "Circular acrophase error", "Absolute amplitude error",
            "Edge sign concordance",
        ]),
        "outputs": ["checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png"],
        "output_hashes": {
            name: _sha256(visualization / name)
            for name in ("checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png", "source_data.csv")
        },
        "summary": summary,
    }
    _write_json(visualization / "figure_manifest.json", figure_manifest)
    with (visualization / "checkpoint_figure.png").open("rb") as handle:
        png_header = handle.read(24)
    if png_header[:8] != b"\x89PNG\r\n\x1a\n":
        raise DynamicFidelityError("checkpoint PNG is invalid")
    png_dimensions = list(struct.unpack(">II", png_header[16:24]))
    _write_json(visualization / "visual_qa_report.json", {
        "technical_status": "PASS",
        "scientific_availability": summary["scientific_availability"],
        "manual_review_status": "PENDING",
        "checked_at_utc": _utc(),
        "quantitative_plot": args.availability == "evaluate",
        "image_model_used": False,
        "white_background": True,
        "png_dpi": 300,
        "png_dimensions": png_dimensions,
        "svg_text_editable": True,
        "font_configuration": "Arial/Helvetica-compatible sans-serif",
        "font_review_status": "PENDING_MANUAL_REVIEW",
        "label_review_status": "PENDING_MANUAL_REVIEW",
        "figure_hashes": {
            name: _sha256(visualization / name)
            for name in ("checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png")
        },
        "missing_trajectories_rendered_as_zero_by_registered_evaluation_policy": (
            args.availability == "evaluate"
        ),
    })
    decision_text = (
        "Scientific availability is NA: " + str(summary["na_reason"])
        if args.availability == "na"
        else "The frozen Global-Top1%-anchored dynamic metrics were computed."
    )
    (visualization / "decision.md").write_text(
        "# Decision\n\n**TECHNICAL PASS; MANUAL REVIEW PENDING.**\n\n"
        + decision_text + " No next formal stage is authorized until manual review.\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = args.output / "dynamic_fidelity_manifest.json"
    manifest = {
        "schema_version": "1.0",
        "artifact": "scheme2_formal_v3_2_dynamic_fidelity",
        "technical_status": "PASS",
        "scientific_availability": summary["scientific_availability"],
        "manual_review_status": "PENDING",
        "completed_at_utc": _utc(),
        "method_id": args.method_id,
        "cell_type": args.cell_type,
        "input_hashes": input_hashes,
        "summary": summary,
        "output_hashes": {
            str(path.relative_to(args.output)).replace("\\", "/"): _sha256(path)
            for path in sorted(args.output.rglob("*"))
            if path.is_file() and path != manifest_path
        },
    }
    _write_json(manifest_path, manifest)
    print(json.dumps({
        "technical_status": "PASS",
        "scientific_availability": summary["scientific_availability"],
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    output_existed = args.output.exists()
    try:
        return _run(args)
    except (Exception, KeyboardInterrupt) as error:
        if not output_existed:
            args.output.mkdir(parents=True, exist_ok=True)
            input_paths = [args.palette, args.method_colors]
            input_paths.extend(path for path in (
                args.universe, args.global_prediction, args.trajectory_prediction,
            ) if path is not None)
            if args.gt_root is not None:
                input_paths.append(args.gt_root / args.cell_type / "gt_edges.csv")
            _write_json(args.output / "dynamic_fidelity_manifest.json", {
                "schema_version": "1.0",
                "artifact": "scheme2_formal_v3_2_dynamic_fidelity",
                "technical_status": "FAIL",
                "failed_at_utc": _utc(),
                "error": f"{type(error).__name__}: {error}",
                "input_hashes": {
                    str(path.resolve()): _sha256(path) for path in input_paths if path.is_file()
                },
            })
            import evaluate_threshold_metrics as threshold

            threshold._write_failure_visualization(
                args.output,
                stage="Scheme 2 formal V3.2 high-confidence dynamic fidelity",
                error=error,
                palette_path=args.palette,
                input_paths=input_paths,
                seed=args.seed,
                parameters={"availability": args.availability, "method_id": args.method_id,
                            "cell_type": args.cell_type, "global_top_fraction": TOP_FRACTION,
                            "zt_hours": list(ZT_HOURS)},
            )
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DynamicFidelityError as error:
        print(f"TECHNICAL FAIL: {error}", file=sys.stderr)
        raise SystemExit(2)
