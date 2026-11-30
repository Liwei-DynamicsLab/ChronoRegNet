from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import (
    ContractError,
    PredictionEdge,
    TruthEdge,
    read_manifest,
    read_prediction_curves,
    read_prediction_edges,
    read_tf_axis,
    read_universe,
    sha256_file,
    write_csv,
    write_json,
)
from .metrics import (
    average_precision,
    centered_root_mean_square,
    circular_distance_hours,
    expected_precision_enrichment,
    median,
    pearson_correlation,
    quantile,
    roc_auc,
    root_mean_square,
    signed_nrmse,
    spearman_correlation,
)


class EvaluationError(RuntimeError):
    pass


def _curve(beta0: float, beta_cos: float, beta_sin: float, steps: int) -> list[float]:
    return [
        beta0
        + beta_cos * math.cos(2.0 * math.pi * index / steps)
        + beta_sin * math.sin(2.0 * math.pi * index / steps)
        for index in range(steps)
    ]


def _prediction_curve(
    edge: PredictionEdge | None,
    explicit_curves: dict[tuple[str, str], list[float]],
    key: tuple[str, str],
    *,
    output_type: str,
    steps: int,
) -> list[float]:
    if key in explicit_curves:
        return explicit_curves[key]
    if edge is None:
        return [0.0] * steps
    if edge.beta0 is not None:
        assert edge.beta_cos is not None and edge.beta_sin is not None
        return _curve(edge.beta0, edge.beta_cos, edge.beta_sin, steps)
    if output_type == "static":
        if edge.static_weight is None:
            raise EvaluationError(f"static method is missing signed weight for {key}")
        return [edge.static_weight] * steps
    if output_type == "continuous":
        raise EvaluationError(f"continuous method is missing a complete curve for {key}")
    return [0.0] * steps


def _peak_hour(values: list[float], orientation: float) -> float | None:
    if orientation not in {-1.0, 1.0}:
        return None
    oriented = [orientation * value for value in values]
    maximum = max(oriented)
    maximizers = [
        index for index, value in enumerate(oriented) if abs(value - maximum) <= 1e-12
    ]
    if len(maximizers) != 1:
        return None
    return 24.0 * maximizers[0] / len(values)


def _json_number(value: float) -> float | None:
    return value if math.isfinite(value) else None


def evaluate_run(
    *,
    universe_path: Path,
    prediction_edges_path: Path,
    prediction_manifest_path: Path,
    output_dir: Path,
    track: str,
    cell_type: str,
    scenario: str | None = None,
    seed: str | None = None,
    prediction_curves_path: Path | None = None,
    tf_axis_path: Path | None = None,
    environment_lock_path: Path | None = None,
    phase_steps: int = 96,
) -> dict[str, Any]:
    if track not in {"end_to_end", "candidate_conditional"}:
        raise EvaluationError("track must be end_to_end or candidate_conditional")
    if phase_steps != 96:
        raise EvaluationError("formal benchmark phase_steps is frozen at 96")
    try:
        manifest = read_manifest(prediction_manifest_path)
        if manifest["cell_type"] != cell_type:
            raise ContractError("manifest cell_type does not match CLI cell_type")
        if scenario is not None and str(manifest.get("scenario", "")) != scenario:
            raise ContractError("manifest scenario does not match CLI scenario")
        if seed is not None and str(manifest["seed"]) != str(seed):
            raise ContractError("manifest seed does not match CLI seed")
        universe = read_universe(
            universe_path, cell_type=cell_type, scenario=scenario, seed=seed
        )
        predictions = read_prediction_edges(prediction_edges_path)
        explicit_curves = (
            {}
            if prediction_curves_path is None
            else read_prediction_curves(prediction_curves_path, phase_steps=phase_steps)
        )
        tf_axis = (
            sorted({edge.source for edge in universe.values()})
            if tf_axis_path is None
            else read_tf_axis(tf_axis_path)
        )
        if environment_lock_path is not None:
            actual_environment_hash = sha256_file(environment_lock_path)
            if actual_environment_hash.lower() != str(
                manifest["environment_lock_sha256"]
            ).lower():
                raise ContractError("environment lock hash does not match manifest")
    except (OSError, ValueError, ContractError) as error:
        raise EvaluationError(str(error)) from error

    unknown = sorted((set(predictions) | set(explicit_curves)) - set(universe))
    if unknown:
        preview = ", ".join(f"{source}->{target}" for source, target in unknown[:5])
        raise EvaluationError(f"prediction contains unmapped edges: {preview}")
    curves_without_edges = sorted(set(explicit_curves) - set(predictions))
    if curves_without_edges:
        preview = ", ".join(
            f"{source}->{target}" for source, target in curves_without_edges[:5]
        )
        raise EvaluationError(f"prediction curve has no matching edge row: {preview}")
    if manifest["function_output_type"] == "none" and explicit_curves:
        raise EvaluationError("function_output_type=none cannot include prediction curves")
    unknown_regulators = sorted(
        {edge.source for edge in universe.values()} - set(tf_axis)
    )
    if unknown_regulators:
        raise EvaluationError(
            "TF axis omits universe regulators: " + ", ".join(unknown_regulators[:5])
        )

    output_type = manifest["function_output_type"]
    function_available = output_type != "none"
    if function_available:
        for key, prediction in predictions.items():
            pred_curve = _prediction_curve(
                prediction,
                explicit_curves,
                key,
                output_type=output_type,
                steps=phase_steps,
            )
            expected_topology_score = root_mean_square(pred_curve)
            if not math.isclose(
                prediction.topology_score,
                expected_topology_score,
                rel_tol=1e-8,
                abs_tol=1e-10,
            ):
                raise EvaluationError(
                    "topology_score disagrees with uncentered prediction RMS: "
                    f"{key}"
                )

    full_primary = [edge for edge in universe.values() if edge.is_primary]
    selected = [
        edge
        for edge in full_primary
        if track == "end_to_end" or edge.is_candidate
    ]
    labels = [edge.is_true for edge in selected]
    if not selected or not any(labels) or all(labels):
        raise EvaluationError("selected topology universe must contain positives and negatives")
    scores = [
        predictions[edge.key].topology_score if edge.key in predictions else 0.0
        for edge in selected
    ]
    topology_ap = average_precision(labels, scores)
    topology_auc = roc_auc(labels, scores)
    prevalence = sum(labels) / len(labels)
    epr = expected_precision_enrichment(labels, scores)
    native_reported_in_universe_n = sum(edge.key in predictions for edge in selected)

    primary_true = [edge for edge in full_primary if edge.is_true]
    candidate_true = [edge for edge in primary_true if edge.is_candidate]
    skeleton_coverage = len(candidate_true) / len(primary_true) if primary_true else math.nan

    per_edge: list[dict[str, Any]] = []
    dynamic_errors: list[float] = []
    dynamic_correlations: list[float] = []
    peak_errors: list[float] = []
    peak_validity: list[bool] = []
    dynamic_labels: list[bool] = []
    dynamic_scores: list[float] = []
    regulator_gt: dict[str, list[float]] = defaultdict(list)
    regulator_pred: dict[str, list[float]] = defaultdict(list)
    for regulator in tf_axis:
        regulator_gt[regulator]
        regulator_pred[regulator]

    for edge in selected:
        gt_curve = _curve(edge.beta0, edge.beta_cos, edge.beta_sin, phase_steps)
        pred_curve = _prediction_curve(
            predictions.get(edge.key),
            explicit_curves,
            edge.key,
            output_type=output_type,
            steps=phase_steps,
        )
        gt_dynamic_score = centered_root_mean_square(gt_curve)
        pred_dynamic_score = centered_root_mean_square(pred_curve)
        if edge.is_dynamic != (gt_dynamic_score > 1e-12):
            raise EvaluationError(
                f"GT dynamic label disagrees with function coefficients: {edge.key}"
            )
        if edge.is_true:
            dynamic_labels.append(edge.is_dynamic)
            dynamic_scores.append(pred_dynamic_score)
        regulator_gt[edge.source].append(gt_dynamic_score if edge.is_true else 0.0)
        regulator_pred[edge.source].append(pred_dynamic_score)

        nrmse_value: float | None = None
        correlation_value: float | None = None
        peak_error_value: float | None = None
        dynamic_eligible = edge.is_true and edge.is_dynamic
        if function_available and dynamic_eligible:
            nrmse_value = signed_nrmse(gt_curve, pred_curve)
            correlation_value = pearson_correlation(gt_curve, pred_curve, constant_value=0.0)
            gt_mean = sum(gt_curve) / len(gt_curve)
            orientation = 1.0 if gt_mean > 0 else -1.0 if gt_mean < 0 else 0.0
            gt_peak = _peak_hour(gt_curve, orientation)
            pred_peak = _peak_hour(pred_curve, orientation)
            if edge.is_peak_eligible:
                if gt_peak is None:
                    raise EvaluationError(
                        f"GT peak-eligible edge has no unique grid peak: {edge.key}"
                    )
                peak_error_value = (
                    12.0
                    if pred_peak is None
                    else circular_distance_hours(gt_peak, pred_peak)
                )
                peak_validity.append(pred_peak is not None)
            dynamic_errors.append(nrmse_value)
            dynamic_correlations.append(correlation_value)
            if peak_error_value is not None:
                peak_errors.append(peak_error_value)

        per_edge.append(
            {
                "source": edge.source,
                "target": edge.target,
                "is_true_edge": int(edge.is_true),
                "is_dynamic_gt": int(edge.is_dynamic),
                "is_candidate": int(edge.is_candidate),
                "topology_score": predictions[edge.key].topology_score
                if edge.key in predictions
                else 0.0,
                "gt_uncentered_rms": root_mean_square(gt_curve),
                "pred_uncentered_rms": root_mean_square(pred_curve)
                if function_available
                else "",
                "gt_centered_rms": gt_dynamic_score,
                "pred_centered_rms": pred_dynamic_score if function_available else "",
                "signed_nrmse": "" if nrmse_value is None else nrmse_value,
                "phase_grid_pearson": ""
                if correlation_value is None
                else correlation_value,
                "peak_phase_error_h": ""
                if peak_error_value is None
                else peak_error_value,
            }
        )

    dynamic_ap = (
        average_precision(dynamic_labels, dynamic_scores)
        if function_available and any(dynamic_labels) and not all(dynamic_labels)
        else math.nan
    )
    regulators = sorted(regulator_gt)
    gt_regulator_scores = [sum(regulator_gt[name]) for name in regulators]
    pred_regulator_scores = [sum(regulator_pred[name]) for name in regulators]
    regulator_rho = (
        spearman_correlation(gt_regulator_scores, pred_regulator_scores)
        if function_available and len(regulators) >= 2
        else math.nan
    )

    input_paths = {
        "evaluation_universe": universe_path,
        "prediction_edges": prediction_edges_path,
        "prediction_manifest": prediction_manifest_path,
    }
    if prediction_curves_path is not None:
        input_paths["prediction_curves"] = prediction_curves_path
    if tf_axis_path is not None:
        input_paths["tf_axis"] = tf_axis_path
    if environment_lock_path is not None:
        input_paths["environment_lock"] = environment_lock_path
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "technical_status": "PASS",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method_id": manifest["method_id"],
        "method_version": manifest["method_version"],
        "method_source_revision": manifest["method_source_revision"],
        "dataset_id": manifest["dataset_id"],
        "replicate_id": manifest["replicate_id"],
        "bootstrap_block_id": manifest["bootstrap_block_id"],
        "cell_type": cell_type,
        "scenario": scenario,
        "seed": seed,
        "track": track,
        "phase_steps": phase_steps,
        "missing_edge_policy": "zero",
        "self_loop_policy": "excluded_from_primary",
        "function_output_type": output_type,
        "tf_axis_mode": "explicit" if tf_axis_path is not None else "universe_fallback",
        "input_sha256": {
            name: sha256_file(path) for name, path in input_paths.items()
        },
        "counts": {
            "topology_universe_n": len(selected),
            "true_edges_n": sum(labels),
            "reported_edges_n": len(predictions),
            "reported_edges_in_universe_n": native_reported_in_universe_n,
            "positive_score_edges_n": sum(value > 0.0 for value in scores),
            "coverage_at_k": min(native_reported_in_universe_n, int(epr["k"]))
            / int(epr["k"]),
            "dynamic_true_edges_n": sum(dynamic_labels),
            "regulators_n": len(regulators),
        },
        "gates": {
            "skeleton_coverage": _json_number(skeleton_coverage),
            "skeleton_true_edges_n": len(candidate_true),
            "end_to_end_true_edges_n": len(primary_true),
        },
        "primary_endpoints": {
            "topology_average_precision": topology_ap,
            "median_signed_dynamic_edge_nrmse": _json_number(median(dynamic_errors)),
        },
        "secondary_metrics": {
            "epr_k_equals_p": _json_number(float(epr["epr"])),
            "epr_expected_tp": _json_number(float(epr["expected_tp"])),
            "epr_min_tp": int(epr["min_tp"]),
            "epr_max_tp": int(epr["max_tp"]),
            "dynamic_vs_static_edge_ap": _json_number(dynamic_ap),
            "circular_peak_phase_mae_h": _json_number(
                sum(peak_errors) / len(peak_errors) if peak_errors else math.nan
            ),
            "peak_valid_fraction": _json_number(
                sum(peak_validity) / len(peak_validity)
                if peak_validity
                else math.nan
            ),
            "dynamic_regulator_spearman": _json_number(regulator_rho),
        },
        "context_metrics": {
            "topology_auroc": topology_auc,
            "topology_prevalence": prevalence,
            "topology_ap_over_prevalence": topology_ap / prevalence,
            "topology_log2_ap_over_prevalence": math.log2(topology_ap / prevalence),
            "median_phase_grid_pearson": _json_number(median(dynamic_correlations)),
            "dynamic_edge_nrmse_q1": _json_number(quantile(dynamic_errors, 0.25)),
            "dynamic_edge_nrmse_q3": _json_number(quantile(dynamic_errors, 0.75)),
            "dynamic_edge_nrmse_iqr": _json_number(
                quantile(dynamic_errors, 0.75) - quantile(dynamic_errors, 0.25)
                if dynamic_errors
                else math.nan
            ),
            "dynamic_edge_nrmse_below_one_fraction": _json_number(
                sum(value < 1.0 for value in dynamic_errors) / len(dynamic_errors)
                if dynamic_errors
                else math.nan
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "metrics.json", summary)
    write_csv(output_dir / "per_edge_metrics.csv", per_edge)
    write_json(
        output_dir / "evaluation_manifest.json",
        {
            "schema_version": "1.0",
            "technical_status": "PASS",
            "evaluator": "circagrn-benchmark 0.2.0",
            "prediction_manifest": manifest,
            "metric_output_sha256": sha256_file(output_dir / "metrics.json"),
            "per_edge_output_sha256": sha256_file(output_dir / "per_edge_metrics.csv"),
        },
    )
    return summary
