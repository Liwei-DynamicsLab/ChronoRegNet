from __future__ import annotations

import argparse
import importlib.util
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


_spec = importlib.util.spec_from_file_location("native_evaluation", Path(__file__).with_name("evaluate_native.py"))
native = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(native)
COHORTS, METHODS, LABELS = native.COHORTS, native.METHODS, native.LABELS
METRICS = native.METRICS
TAU = 2 * np.pi
TIE_TOLERANCE = 32 * np.finfo(float).eps
DEGENERACY_TOLERANCE = 1e-12
PHASE_EQUIVALENCE_TOLERANCE = 1e-8


def fit_calibration(training_phase_rad, training_sample_zt_h):
    phase = np.asarray(training_phase_rad, dtype=float)
    zt = np.asarray(training_sample_zt_h, dtype=float)
    if phase.ndim != 1 or phase.shape != zt.shape or not phase.size:
        raise ValueError("Calibration requires equally sized, nonempty training vectors")
    if not np.isfinite(phase).all() or not np.isfinite(zt).all():
        raise ValueError("Calibration inputs must be finite")
    if np.any((zt < 0) | (zt >= 24)):
        raise ValueError("Sample ZT must lie in [0, 24)")
    moments = np.array([np.mean(np.exp(1j * (zt * np.pi / 12 - sign * phase)))
                        for sign in (1, -1)])
    scores = np.abs(moments)
    selected = int(scores[1] > scores[0] + TIE_TOLERANCE)
    sign = (1, -1)[selected]
    weak = bool(scores[selected] <= DEGENERACY_TOLERANCE)
    shift = 0.0 if weak else float(np.angle(moments[selected]))
    return dict(sign=sign, shift_rad=shift, shift_h=shift * 12 / np.pi,
                r_plus=float(scores[0]), r_minus=float(scores[1]),
                r_gap=float(abs(scores[0] - scores[1])), selected_resultant=float(scores[selected]),
                n_train=int(phase.size),
                direction_tied=bool(abs(scores[0] - scores[1]) <= TIE_TOLERANCE),
                offset_unidentified=weak,
                constant_training_phase=bool(abs(np.mean(np.exp(1j * phase))) >= 1 - DEGENERACY_TOLERANCE),
                degenerate=weak or bool(abs(scores[0] - scores[1]) <= TIE_TOLERANCE))


def apply_calibration(phase_rad, parameters):
    return np.mod(parameters["sign"] * np.asarray(phase_rad) + parameters["shift_rad"], TAU)


def circular_error_h(predicted, truth):
    return np.abs(np.angle(np.exp(1j * (np.asarray(predicted) - np.asarray(truth))))) * 12 / np.pi


def recheck(records, evidence, label):
    fresh = native.Evidence()
    for expected in records:
        actual = fresh.record(expected["path"])
        for field in ("bytes", "md5", "sha256"):
            evidence.check(actual[field] == expected[field], f"{label}: {expected['path']} {field}")


def load_calibration_cohort(root, cohort, protocol, evidence):
    folder = root / "data" / cohort
    path = folder / "input_manifest.json"
    expected = next(row["input_manifest"] for row in protocol["cohorts"] if row["cohort"] == cohort)
    evidence.verify(path, expected, f"{cohort}: frozen input manifest")
    manifest = native.read_json(path)
    for filename, registered in manifest["outputs"].items():
        evidence.verify(folder / filename, registered, f"{cohort}: {filename}")
    rows = native.read_csv(folder / "cell_mapping.csv")
    size = int(manifest["cells"])
    row_ids = [row["row_id"] for row in rows]
    evidence.check(len(rows) == size and len(set(row_ids)) == size, f"{cohort}: complete unique mapping IDs")
    zt = np.array([float(row["sample_zt_h"]) for row in rows])
    ct = np.array([int(row["cell_type_id"]) for row in rows])
    evidence.check(np.isfinite(zt).all() and np.all((zt >= 0) & (zt < 24)), f"{cohort}: finite mapping ZT")
    train = np.load(folder / "train_idx.npy", allow_pickle=False)
    val = np.load(folder / "val_idx.npy", allow_pickle=False)
    joined = np.concatenate((train, val))
    evidence.check(np.issubdtype(joined.dtype, np.integer), f"{cohort}: integer split")
    evidence.check(np.array_equal(np.sort(joined), np.arange(size)), f"{cohort}: disjoint exhaustive split")
    evidence.check(len(train) == manifest["seed_selection_cells"], f"{cohort}: frozen training count")
    split = np.full(size, "val", dtype="<U5")
    split[train] = "train"
    return dict(folder=folder, manifest=manifest, row_ids=row_ids, zt=zt, ct=ct,
                train=train, val=val, split=split)


def load_registered_phase(root, method, cohort, data, evidence):
    folder = native.location(root, method, cohort)
    manifest_path = folder / "method_manifest.json"
    manifest = native.read_json(manifest_path)
    evidence.record(manifest_path)
    if method == "clockvae":
        evidence.verify(data["folder"] / "input_manifest.json", manifest["input_manifest"],
                        f"{method}/{cohort}: model input")
        path = folder / "predictions.csv"
        evidence.verify(path, manifest["predictions"], f"{method}/{cohort}: registered predictions")
    else:
        for name, filename in (("input", "method_input.npz"), ("gene_names", "gene_names.txt")):
            evidence.verify(data["folder"] / filename, manifest[name], f"{method}/{cohort}: {name}")
        path = folder / ("predictions.csv" if method == "tempo" else "native_phase.csv")
        evidence.verify(path, native.output_record(manifest, path), f"{method}/{cohort}: registered phase")
    rows = native.read_csv(path)
    evidence.check([row["row_id"] for row in rows] == data["row_ids"], f"{method}/{cohort}: exact row identity")
    field = {"clockvae": "theta_pred", "tempo": "pred_phase_rad"}.get(method, "native_phase_rad")
    phase = np.array([float(row[field]) for row in rows])
    evidence.check(np.isfinite(phase).all(), f"{method}/{cohort}: finite registered phase")
    evidence.check(np.all((phase >= 0) & (phase <= TAU + 1e-6)), f"{method}/{cohort}: circular range")
    relative, origin_shift = phase.copy(), 0.0
    if method == "tempo":
        relative_path = folder / "native_relative_phase.csv"
        evidence.verify(relative_path, native.output_record(manifest, relative_path), f"{method}/{cohort}: relative phase")
        relative_rows = native.read_csv(relative_path)
        evidence.check([row["row_id"] for row in relative_rows] == data["row_ids"], f"{method}/{cohort}: relative IDs")
        relative = np.array([float(row["native_phase_rad"]) for row in relative_rows])
        origin_shift = float(manifest["absolute_phase_rule"]["added_phase_rad"])
        residual = np.angle(np.exp(1j * (phase - relative - origin_shift)))
        evidence.check(np.max(np.abs(residual)) < PHASE_EQUIVALENCE_TOLERANCE,
                       f"{method}/{cohort}: official reference conversion")
        evidence.check(manifest["native_evidence"]["passed"], f"{method}/{cohort}: native evidence passed")
    return dict(phase=phase, relative=relative, origin_shift=origin_shift,
                raw=np.array([float(row.get("raw_pseudotime_rad", relative[index]))
                              for index, row in enumerate(rows)]),
                rows=rows, manifest=manifest, path=path)


def summarize(method, cohort, data, errors, precalibration=None):
    summary = dict(method=method, method_label=LABELS.get(method, "Sample ZT baseline"), cohort=cohort,
                   cells=len(data["row_ids"]), seed_count=data["manifest"]["seed_count"],
                   performance_status="TRAINING_ZT_CALIBRATED" if method in METHODS else "DIRECT_SAMPLE_ZT_BASELINE",
                   authority_replaced=False)
    draws, groups = [], []
    for subset in ("all", "train", "val"):
        mask = np.ones(len(errors), dtype=bool) if subset == "all" else data["split"] == subset
        summary[f"{subset}_n_cells"] = int(mask.sum())
        values = native.metric_values(errors[mask])
        sampled = native.bootstrap(errors[mask], data["ct"][mask], data["zt"][mask])
        lower, upper = np.quantile(sampled, (0.025, 0.975), axis=0)
        for index, metric in enumerate(METRICS):
            summary[f"{subset}_{metric}"] = float(values[index])
            summary[f"{subset}_{metric}_ci_low"] = float(lower[index])
            summary[f"{subset}_{metric}_ci_high"] = float(upper[index])
        summary[f"{subset}_precalibration_mae_h"] = float(np.mean(precalibration[mask])) if precalibration is not None else None
        for index, estimates in enumerate(sampled):
            draws.append(dict(method=method, cohort=cohort, split=subset, draw=index + 1,
                              **dict(zip(METRICS, map(float, estimates)))))
        for c, z in sorted(set(zip(data["ct"][mask].tolist(), data["zt"][mask].tolist()))):
            selected = mask & (data["ct"] == c) & (data["zt"] == z)
            groups.append(dict(method=method, cohort=cohort, split=subset, cell_type_id=c, sample_zt_h=z,
                               n_cells=int(selected.sum()),
                               **dict(zip(METRICS, map(float, native.metric_values(errors[selected]))))))
    return summary, draws, groups


def freeze_predictions(root, output, protocol, evidence):
    cohorts, predictions, calibration, frozen_rows = {}, {}, [], []
    for cohort in COHORTS:
        data = load_calibration_cohort(root, cohort, protocol, evidence)
        cohorts[cohort] = data
        for method in METHODS:
            prediction = load_registered_phase(root, method, cohort, data, evidence)
            train = data["train"]
            parameters = fit_calibration(prediction["phase"][train], data["zt"][train])
            calibrated = apply_calibration(prediction["phase"], parameters)
            net_shift = float(np.mod(parameters["shift_rad"] + parameters["sign"] * prediction["origin_shift"], TAU))
            equivalent_residual = 0.0
            if method == "tempo":
                relative_fit = fit_calibration(prediction["relative"][train], data["zt"][train])
                relative_result = apply_calibration(prediction["relative"], relative_fit)
                equivalent_residual = float(np.max(np.abs(np.angle(np.exp(1j * (calibrated - relative_result))))))
                evidence.check(equivalent_residual < PHASE_EQUIVALENCE_TOLERANCE,
                               f"{method}/{cohort}: one calibration equivalent from either origin")
            parameters.update(method=method, method_label=LABELS[method], cohort=cohort,
                              cells=len(data["row_ids"]), tempo_origin_shift_rad=prediction["origin_shift"],
                              net_shift_from_native_rad=net_shift,
                              tempo_relative_route_max_difference_rad=equivalent_residual)
            calibration.append(parameters)
            prediction.update(calibrated=calibrated, parameters=parameters)
            predictions[method, cohort] = prediction
            for index, row_id in enumerate(data["row_ids"]):
                frozen_rows.append(dict(method=method, cohort=cohort, row_id=row_id,
                    split=str(data["split"][index]), native_phase_rad=float(prediction["relative"][index]),
                    precalibration_phase_rad=float(prediction["phase"][index]),
                    calibrated_phase_rad=float(calibrated[index]),
                    sign=parameters["sign"], shift_rad=parameters["shift_rad"]))
    evidence.check(len(calibration) == 16 and len(frozen_rows) == 66640, "All parameters and predictions exist before truth loading")
    native.write_csv(output / "calibration.csv", calibration)
    native.write_csv(output / "frozen_predictions.csv", frozen_rows)
    source_records = list(evidence.files.values())
    recheck(source_records, evidence, "Pre-freeze source identity")
    frozen_identity = [evidence.record(output / filename) for filename in ("calibration.csv", "frozen_predictions.csv")]
    receipt = dict(status="ALL_PARAMETERS_AND_PREDICTIONS_FROZEN_BEFORE_TRUTH_LOADING",
                   frozen_at=datetime.now(timezone.utc).isoformat(), parameter_rows=len(calibration),
                   prediction_rows=len(frozen_rows), truth_values_loaded=False,
                   calibration_inputs="Only each cohort's training predictions and training sample ZT",
                   frozen_artifacts=frozen_identity, source_artifacts=source_records,
                   source_hashes_rechecked_before_freeze=True)
    native.write_json(output / "stage1_frozen.json", receipt)
    evidence.record(output / "stage1_frozen.json")
    return cohorts, predictions, receipt


def load_scoring_truth(data, cohort, evidence):
    path = data["folder"] / "evaluation_truth.npz"
    evidence.verify(path, data["manifest"]["outputs"][path.name], f"{cohort}: scoring truth identity")
    with np.load(path, allow_pickle=False) as archive:
        truth = {key: archive[key] for key in archive.files}
    evidence.check(truth["row_id"].tolist() == data["row_ids"], f"{cohort}: truth row axis")
    evidence.check(np.array_equal(truth["sample_zt"], data["zt"]), f"{cohort}: truth mapping ZT equality")
    evidence.check(np.array_equal(truth["cell_type_id"], data["ct"]), f"{cohort}: truth mapping CT equality")
    theta = truth["theta_true"]
    evidence.check(np.isfinite(theta).all() and np.all((theta >= 0) & (theta <= TAU)), f"{cohort}: valid circular truth")
    evidence.check(len(theta) == len(data["row_ids"]), f"{cohort}: truth size")
    return truth


def score_predictions(output, cohorts, predictions, frozen, evidence):
    recheck(frozen["frozen_artifacts"] + frozen["source_artifacts"], evidence, "Before scoring")
    summaries, baseline, per_cell, draws, groups, comparisons = [], [], [], [], [], []
    for cohort in COHORTS:
        data = cohorts[cohort]
        truth = load_scoring_truth(data, cohort, evidence)
        direct_error = circular_error_h(data["zt"] * np.pi / 12, truth["theta_true"])
        summary, sampled, grouped = summarize("direct_sample_zt", cohort, data, direct_error)
        baseline.append(summary)
        draws.extend(sampled)
        groups.extend(grouped)
        for method in METHODS:
            prediction = predictions[method, cohort]
            errors = circular_error_h(prediction["calibrated"], truth["theta_true"])
            absolute_defined = method in ("clockvae", "tempo")
            before = circular_error_h(prediction["phase"], truth["theta_true"]) if absolute_defined else None
            summary, sampled, grouped = summarize(method, cohort, data, errors, before)
            summaries.append(summary)
            draws.extend(sampled)
            groups.extend(grouped)
            comparison = dict(method=method, cohort=cohort, cells=summary["cells"],
                              native_absolute_origin_identified=absolute_defined,
                              comparison_status="SAME_PREDICTIONS_DIFFERENT_ORIGIN" if absolute_defined else "NATIVE_ABSOLUTE_ORIGIN_UNIDENTIFIED",
                              authority_replaced=False)
            for subset in ("all", "train", "val"):
                comparison[f"{subset}_native_mae_h"] = summary[f"{subset}_precalibration_mae_h"]
                comparison[f"{subset}_calibrated_mae_h"] = summary[f"{subset}_mae_h"]
                comparison[f"{subset}_delta_mae_h"] = summary[f"{subset}_mae_h"] - summary[f"{subset}_precalibration_mae_h"] if absolute_defined else None
            comparisons.append(comparison)
            for index, row_id in enumerate(data["row_ids"]):
                per_cell.append(dict(method=method, method_label=LABELS[method], cohort=cohort,
                    cells=len(data["row_ids"]), row_id=row_id, split=str(data["split"][index]),
                    cell_type_id=int(data["ct"][index]), sample_zt_h=float(data["zt"][index]),
                    true_phase_rad=float(truth["theta_true"][index]), true_h=float(truth["t_true_h"][index]),
                    raw_coordinate_rad=float(prediction["raw"][index]),
                    native_phase_rad=float(prediction["relative"][index]),
                    precalibration_phase_rad=float(prediction["phase"][index]),
                    calibrated_phase_rad=float(prediction["calibrated"][index]),
                    calibrated_h=float(prediction["calibrated"][index] * 12 / np.pi),
                    precalibration_absolute_error_h=float(before[index]) if absolute_defined else None,
                    calibrated_error_h=float(errors[index]), direct_zt_error_h=float(direct_error[index]),
                    posterior_kappa=float(prediction["rows"][index]["posterior_kappa"]) if method == "clockvae" else None))
    evidence.check(len(summaries) == len(comparisons) == 16 and len(baseline) == 4, "Complete method and separate baseline summaries")
    evidence.check(len(per_cell) == 66640, "Complete paired per-cell evaluation")
    evidence.check(all(row["precalibration_absolute_error_h"] is None for row in per_cell if row["method"] in ("cyclum", "cyclops")),
                   "Undefined native absolute errors remain missing")
    for name, rows in (("summary.csv", summaries), ("baseline_summary.csv", baseline),
                       ("per_cell.csv", per_cell), ("bootstrap_draws.csv", draws),
                       ("metrics_by_ct_zt.csv", groups), ("compare_native.csv", comparisons)):
        native.write_csv(output / name, rows)
    recheck(frozen["frozen_artifacts"] + frozen["source_artifacts"], evidence, "After scoring")
    return summaries, baseline


def validate_prior_evaluation(root, cohorts, predictions, evidence):
    folder = root / "evaluation/final_comparison/native"
    path = folder / "acceptance.json"
    acceptance = native.read_json(path)
    evidence.record(path)
    evidence.check(acceptance["native_method_cohort_rows"] == 16, "Prior native evaluation has all sixteen method cohorts")
    summary_path = folder / "summary.csv"
    prior_records = acceptance["output_artifacts"]
    expected = next(row for row in prior_records if Path(row["path"]).name == summary_path.name)
    evidence.verify(summary_path, expected, "Prior native summary")
    per_cell_path = folder / "per_cell.csv"
    expected = next(row for row in prior_records if Path(row["path"]).name == per_cell_path.name)
    evidence.verify(per_cell_path, expected, "Prior native per-cell evaluation")
    rows = native.read_csv(per_cell_path)
    evidence.check(len(rows) == 66640, "Prior native per-cell row count")
    indexed = {(method, cohort): [] for cohort in COHORTS for method in METHODS}
    for row in rows:
        indexed[row["method"], row["cohort"]].append(row)
    for (method, cohort), recorded in indexed.items():
        data, prediction = cohorts[cohort], predictions[method, cohort]
        evidence.check([row["row_id"] for row in recorded] == data["row_ids"], f"{method}/{cohort}: prior native row identity")
        phase = np.array([float(row["native_phase_rad"]) for row in recorded])
        evidence.check(np.array_equal(phase, prediction["relative"]), f"{method}/{cohort}: unchanged registered native predictions")


def render_report(output, summaries, baseline):
    template = Path(__file__).with_name("ZT_REPORT_ZH_TEMPLATE.md")
    lines = []
    for row in summaries:
        lines.append("| " + " | ".join((row["method_label"], str(row["cells"]), str(row["val_n_cells"]),
            f"{row['val_mae_h']:.4f}", f"[{row['val_mae_h_ci_low']:.4f}, {row['val_mae_h_ci_high']:.4f}]")) + " |")
    base_lines = [f"| {row['cells']} | {row['val_mae_h']:.4f} |" for row in baseline]
    report = template.read_text(encoding="utf-8").replace("{{RESULT_TABLE}}", "\n".join(lines)).replace("{{BASELINE_TABLE}}", "\n".join(base_lines))
    (output / "RESULTS_ZH.md").write_text(report, encoding="utf-8")


def run(root, output):
    if output.exists():
        raise FileExistsError(f"Output must be a new directory: {output}")
    evidence = native.Evidence()
    protocol_path = root / "protocol.json"
    protocol = native.read_json(protocol_path)
    evidence.record(protocol_path)
    evidence.check(protocol["evaluation_scope"].startswith("all cells"), "Frozen transductive fitting scope")
    output.mkdir(parents=True, exist_ok=False)
    code = output / "code"
    code.mkdir()
    for filename in ("evaluate_zt.py", "evaluate_native.py", "ZT_REPORT_ZH_TEMPLATE.md"):
        source = Path(__file__).with_name(filename)
        evidence.record(source)
        shutil.copy2(source, code / filename)
    authorization = dict(date="2026-10-22", source="Direct user authorization in this chat",
        request="Keep official fits unchanged, add common training-set sample-ZT calibration to four methods, retain uncalibrated results",
        truth_used_for_calibration=False, validation_zt_used_for_calibration=False,
        validation_truth_used_for_calibration=False, replacement_authorized=False)
    native.write_json(output / "authorization.json", authorization)
    evidence.record(output / "authorization.json")
    calibration_protocol = dict(schema="training-zt-calibration-1.0", methods=METHODS, cohorts=COHORTS,
        calibration=dict(model="mod(sign * phase + shift, 2*pi)", signs=[1, -1],
            offset="arg(mean(exp(i*(training_sample_zt_rad-sign*training_phase_rad))))",
            objective="maximize training residual resultant length; not validation MAE",
            ties="Prefer sign +1 within floating-point tolerance", tie_tolerance=TIE_TOLERANCE,
            zero_resultant="Shift zero when resultant <= degeneracy tolerance; report, never discard",
            degeneracy_tolerance=DEGENERACY_TOLERANCE,
            scope="One global transform per method and cohort; no per-CT or per-cell transformation",
            tempo="Registered official-reference phase; fixed origin shift is absorbed by the fitted offset, never an additional independently fitted transform",
            old_project_orientation_gate="NOT_APPLIED"),
        execution_order=["Hash registered inputs without loading truth values", "Fit all sixteen training-only calibrations",
                         "Freeze and hash all parameters and cell predictions", "Load truth for scoring only"],
        evaluation=dict(primary_split="val", secondary_splits=["all", "train"],
            scope="Comparators were fitted transductively on all cohort cells; ClockVAE retained its internal training/validation split and validation checkpoint selection. Held-out calibration labels are not an independent expression-data generalization test",
            direct_sample_zt="Separate baseline using each scored cell's sample ZT directly; not ClockVAE ZT-only"),
        bootstrap=dict(draws=native.BOOTSTRAP_DRAWS, seed=native.BOOTSTRAP_SEED,
            strata="Observed cell_type_id x sample_zt_h within each reported split",
            interval="Percentile 95% conditional cell-resampling interval; parameters fixed",
            excludes=["Calibration-parameter estimation uncertainty", "Training initialization uncertainty", "Biological replicate uncertainty"]),
        decision="HOLD_FOR_AUTHOR_DECISION", authority_replaced=False)
    native.write_json(output / "protocol.json", calibration_protocol)
    evidence.record(output / "protocol.json")
    cohorts, predictions, frozen = freeze_predictions(root, output, protocol, evidence)
    summaries, baseline = score_predictions(output, cohorts, predictions, frozen, evidence)
    validate_prior_evaluation(root, cohorts, predictions, evidence)
    render_report(output, summaries, baseline)
    artifacts = [evidence.record(path) for path in sorted(output.rglob("*")) if path.is_file()]
    native.write_json(output / "identity_index.json", dict(files=list(evidence.files.values())))
    acceptance = dict(status="TRAINING_ZT_CALIBRATED_EVALUATION_COMPLETE_VISUAL_REVIEW_PENDING",
        created_at=datetime.now(timezone.utc).isoformat(), method_cohort_rows=16,
        baseline_rows=4, per_cell_rows=66640, checks=evidence.checks,
        training_started=False, original_predictions_modified=False, truth_used_for_calibration=False,
        validation_zt_used_for_calibration=False, all_parameters_frozen_before_truth_loading=True,
        original_and_frozen_hashes_rechecked_before_and_after_scoring=True,
        bootstrap=calibration_protocol["bootstrap"], transductive_scope=calibration_protocol["evaluation"]["scope"],
        source_code=evidence.record(Path(__file__)), output_artifacts=artifacts,
        authority_replaced=False, decision="HOLD_FOR_AUTHOR_DECISION")
    native.write_json(output / "acceptance.json", acceptance)
    print(f"{acceptance['status']}: {len(evidence.checks)} checks; {output}")


def main():
    parser = argparse.ArgumentParser(description="Calibrate frozen benchmark phases using training sample ZT only.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
