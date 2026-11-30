from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


COHORTS = ("n_00060", "n_00600", "n_06000", "n_10000")
METHODS = ("clockvae", "tempo", "cyclum", "cyclops")
LABELS = dict(clockvae="ClockVAE", tempo="Tempo", cyclum="Cyclum", cyclops="CYCLOPS")
METRICS = ("mae_h", "rmse_h", "medae_h")
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 2026
UNIDENTIFIED = "ABSOLUTE_ORIGIN_NOT_IDENTIFIED"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Evidence:
    def __init__(self):
        self.files = {}
        self.checks = []

    def record(self, path):
        path = Path(path).resolve(strict=True)
        key = str(path)
        if key not in self.files:
            md5, sha256 = hashlib.md5(), hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    md5.update(block)
                    sha256.update(block)
            self.files[key] = dict(path=key, bytes=path.stat().st_size,
                                   md5=md5.hexdigest(), sha256=sha256.hexdigest())
        return self.files[key]

    def check(self, condition, name):
        if not bool(condition):
            raise ValueError(name)
        self.checks.append(dict(check=name, status="PASS"))

    def verify(self, path, expected, name):
        actual = self.record(path)
        for field in ("bytes", "md5", "sha256"):
            if field in expected:
                self.check(actual[field] == expected[field], f"{name}: {field}")
        self.check("sha256" in expected, f"{name}: registered SHA-256 present")
        return actual


def location(root, method, cohort):
    base = root
    if method == "clockvae":
        base /= "retries/clockvae_gpu"
    elif method == "cyclum":
        base /= "retries/cyclum_native"
    elif cohort == "n_10000" and method == "tempo":
        base /= "retries/memory_batched"
    elif cohort == "n_10000" and method == "cyclops":
        base /= "retries/cyclops_recorded"
    return base / "results" / method / cohort


def output_record(manifest, path):
    outputs = manifest["outputs"]
    if isinstance(outputs, list):
        return next(entry for entry in outputs if Path(entry["path"]).resolve() == path.resolve())
    return outputs[path.name]


def load_cohort(root, cohort, protocol, evidence):
    folder = root / "data" / cohort
    manifest_path = folder / "input_manifest.json"
    expected = next(entry["input_manifest"] for entry in protocol["cohorts"] if entry["cohort"] == cohort)
    evidence.verify(manifest_path, expected, f"{cohort}: input manifest")
    manifest = read_json(manifest_path)
    for name, registered in manifest["outputs"].items():
        evidence.verify(folder / name, registered, f"{cohort}: {name}")
    with np.load(folder / "evaluation_truth.npz", allow_pickle=False) as archive:
        truth = {key: archive[key] for key in archive.files}
    size = manifest["cells"]
    evidence.check(all(len(value) == size for value in truth.values()), f"{cohort}: truth dimensions")
    evidence.check(len(set(truth["row_id"].tolist())) == size, f"{cohort}: unique row IDs")
    evidence.check(np.isfinite(truth["theta_true"]).all(), f"{cohort}: finite truth")
    evidence.check(np.all((truth["theta_true"] >= 0) & (truth["theta_true"] <= 2 * np.pi)),
                   f"{cohort}: circular truth range")
    mapping = read_csv(folder / "cell_mapping.csv")
    evidence.check([row["row_id"] for row in mapping] == truth["row_id"].tolist(), f"{cohort}: mapping IDs")
    zt = np.array([int(row["sample_zt_h"]) for row in mapping])
    ct = np.array([int(row["cell_type_id"]) for row in mapping])
    evidence.check(np.array_equal(zt, truth["sample_zt"]), f"{cohort}: mapping ZT equality")
    evidence.check(np.array_equal(ct, truth["cell_type_id"]), f"{cohort}: mapping CT equality")
    train = np.load(folder / "train_idx.npy", allow_pickle=False)
    val = np.load(folder / "val_idx.npy", allow_pickle=False)
    joined = np.concatenate((train, val))
    evidence.check(np.issubdtype(joined.dtype, np.integer), f"{cohort}: integer split indices")
    evidence.check(np.array_equal(np.sort(joined), np.arange(size)), f"{cohort}: disjoint exhaustive split")
    evidence.check(len(train) == manifest["seed_selection_cells"], f"{cohort}: seed selection training count")
    split = np.full(size, "val", dtype="<U5")
    split[train] = "train"
    return dict(folder=folder, manifest=manifest, truth=truth, ct=ct, zt=zt, split=split)


def load_phase(root, method, cohort, cohort_data, evidence):
    folder = location(root, method, cohort)
    manifest_path = folder / "method_manifest.json"
    manifest = read_json(manifest_path)
    evidence.record(manifest_path)
    if method == "clockvae":
        evidence.verify(cohort_data["folder"] / "input_manifest.json", manifest["input_manifest"],
                        f"{method}/{cohort}: model input manifest")
        path = folder / "predictions.csv"
        evidence.verify(path, manifest["predictions"], f"{method}/{cohort}: predictions")
    else:
        for name, filename in (("input", "method_input.npz"), ("gene_names", "gene_names.txt")):
            evidence.verify(cohort_data["folder"] / filename, manifest[name], f"{method}/{cohort}: {name}")
        path = folder / ("predictions.csv" if method == "tempo" else "native_phase.csv")
        evidence.verify(path, output_record(manifest, path), f"{method}/{cohort}: phase output")
    rows = read_csv(path)
    truth = cohort_data["truth"]
    evidence.check([row["row_id"] for row in rows] == truth["row_id"].tolist(),
                   f"{method}/{cohort}: exact row identity")
    field = "theta_pred" if method == "clockvae" else "pred_phase_rad" if method == "tempo" else "native_phase_rad"
    phase = np.array([float(row[field]) for row in rows])
    evidence.check(np.isfinite(phase).all(), f"{method}/{cohort}: finite phase")
    evidence.check(np.all((phase >= 0) & (phase <= 2 * np.pi + 1e-6)), f"{method}/{cohort}: phase range")
    native = phase.copy()
    if method == "tempo":
        native_path = folder / "native_relative_phase.csv"
        evidence.verify(native_path, output_record(manifest, native_path), f"{method}/{cohort}: native relative phase")
        native_rows = read_csv(native_path)
        evidence.check([row["row_id"] for row in native_rows] == truth["row_id"].tolist(),
                       f"{method}/{cohort}: native phase IDs")
        native = np.array([float(row["native_phase_rad"]) for row in native_rows])
        expected = (native + manifest["absolute_phase_rule"]["added_phase_rad"]) % (2 * np.pi)
        residual = np.angle(np.exp(1j * (phase - expected)))
        evidence.check(np.max(np.abs(residual)) < 1e-8, f"{method}/{cohort}: existing official-reference conversion")
        evidence.check(manifest["native_evidence"]["passed"], f"{method}/{cohort}: native evidence accepted")
    return dict(manifest=manifest, phase=phase, native=native, rows=rows, path=path)


def metric_values(errors):
    return np.array((np.mean(errors), np.sqrt(np.mean(errors**2)), np.median(errors)))


def bootstrap(errors, ct, zt):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strata = [np.flatnonzero((ct == c) & (zt == z)) for c, z in sorted(set(zip(ct.tolist(), zt.tolist())))]
    estimates = np.empty((BOOTSTRAP_DRAWS, 3))
    for start in range(0, BOOTSTRAP_DRAWS, 100):
        count = min(100, BOOTSTRAP_DRAWS - start)
        sample = np.concatenate([errors[index[rng.integers(len(index), size=(count, len(index)))]]
                                 for index in strata], axis=1)
        estimates[start:start + count] = np.column_stack((sample.mean(axis=1),
            np.sqrt(np.mean(sample**2, axis=1)), np.median(sample, axis=1)))
    return estimates


def evaluation_rows(method, cohort, data, prediction):
    size = len(data["split"])
    available = method in ("clockvae", "tempo")
    status = "NATIVE_ABSOLUTE_PHASE_MEASURED" if available else UNIDENTIFIED
    errors = np.abs(np.angle(np.exp(1j * (prediction["phase"] - data["truth"]["theta_true"])))) * 12 / np.pi if available else None
    summary = dict(method=method, method_label=LABELS[method], cohort=cohort, cells=size,
                   seed_count=data["manifest"]["seed_count"], performance_status=status,
                   absolute_phase_identified=available, authority_replaced=False)
    draws, groups, cells = [], [], []
    for subset in ("all", "train", "val"):
        mask = np.ones(size, dtype=bool) if subset == "all" else data["split"] == subset
        summary[f"{subset}_n_cells"] = int(mask.sum())
        for metric in METRICS:
            for suffix in ("", "_ci_low", "_ci_high"):
                summary[f"{subset}_{metric}{suffix}"] = None
        if not available:
            continue
        values = metric_values(errors[mask])
        sampled = bootstrap(errors[mask], data["ct"][mask], data["zt"][mask])
        lower, upper = np.quantile(sampled, (0.025, 0.975), axis=0)
        for index, metric in enumerate(METRICS):
            summary[f"{subset}_{metric}"] = float(values[index])
            summary[f"{subset}_{metric}_ci_low"] = float(lower[index])
            summary[f"{subset}_{metric}_ci_high"] = float(upper[index])
        for index, values in enumerate(sampled):
            draws.append(dict(method=method, cohort=cohort, split=subset, draw=index + 1,
                              **dict(zip(METRICS, map(float, values)))))
        for c, z in sorted(set(zip(data["ct"][mask].tolist(), data["zt"][mask].tolist()))):
            selected = mask & (data["ct"] == c) & (data["zt"] == z)
            groups.append(dict(method=method, cohort=cohort, split=subset, cell_type_id=c, sample_zt_h=z,
                n_cells=int(selected.sum()), **dict(zip(METRICS, map(float, metric_values(errors[selected]))))))
    for index, row_id in enumerate(data["truth"]["row_id"]):
        row = dict(method=method, cohort=cohort, row_id=str(row_id), split=str(data["split"][index]),
                   cell_type_id=int(data["ct"][index]), sample_zt_h=int(data["zt"][index]),
                   true_phase_rad=float(data["truth"]["theta_true"][index]),
                   true_h=float(data["truth"]["t_true_h"][index]),
                   native_phase_rad=float(prediction["native"][index]),
                   raw_coordinate_rad=float(prediction["rows"][index].get("raw_pseudotime_rad", prediction["native"][index])),
                   absolute_phase_rad=float(prediction["phase"][index]) if available else None,
                   absolute_error_h=float(errors[index]) if available else None,
                   posterior_kappa=float(prediction["rows"][index]["posterior_kappa"]) if method == "clockvae" else None,
                   performance_status=status)
        cells.append(row)
    return summary, cells, draws, groups


def load_archived(root, method, cohort, data, evidence):
    original = Path(data["manifest"]["original_input"]["path"]).parents[4]
    folder = original / "evaluation/verified" / method / cohort
    manifest_path = folder / "evaluation_manifest.json"
    manifest = read_json(manifest_path)
    evidence.record(manifest_path)
    truth = data["folder"] / "evaluation_truth.npz"
    evidence.verify(truth, manifest["truth"], f"archived/{method}/{cohort}: identical truth")
    path = folder / "metrics.json"
    evidence.verify(path, manifest["outputs"]["metrics.json"], f"archived/{method}/{cohort}: metrics")
    content = read_json(path)
    row = dict(method=method, cohort=cohort, cells=len(data["split"]),
               archived_metrics_path=str(path), truth_sha256=evidence.record(truth)["sha256"],
               **content["primary"])
    return row, content


def run(root, output):
    if output.exists():
        raise FileExistsError(f"Output must be a new directory: {output}")
    evidence = Evidence()
    protocol_path = root / "protocol.json"
    protocol = read_json(protocol_path)
    evidence.record(protocol_path)
    evidence.check(protocol["evaluation_scope"].startswith("all cells"), "Frozen all-cell transductive scope")
    summaries, cells, draws, groups, archived, comparisons, archived_json = [], [], [], [], [], [], []
    for cohort in COHORTS:
        data = load_cohort(root, cohort, protocol, evidence)
        for method in METHODS:
            prediction = load_phase(root, method, cohort, data, evidence)
            summary, per_cell, sampled, by_group = evaluation_rows(method, cohort, data, prediction)
            summaries.append(summary)
            cells.extend(per_cell)
            draws.extend(sampled)
            groups.extend(by_group)
            old, old_json = load_archived(root, method, cohort, data, evidence)
            archived.append(old)
            archived_json.append(dict(method=method, cohort=cohort, metrics=old_json))
            comparable = method in ("clockvae", "tempo")
            change = "Frozen 27-seed checkpoint inference versus per-scale refitting with 1%-detected seeds" if method == "clockvae" else "Input panel and implementation/prior settings changed; not a causal seed-only comparison"
            comparisons.append(dict(method=method, cohort=cohort, cells=summary["cells"],
                archived_mae_h=old["circular_mae_h"], native_mae_h=summary["all_mae_h"],
                delta_mae_h=summary["all_mae_h"] - old["circular_mae_h"] if comparable else None,
                comparison_status="DESCRIPTIVE_ONLY" if comparable else UNIDENTIFIED,
                same_truth_sha256=True, scope=change, authority_replaced=False))
    evidence.check(len(summaries) == len(archived) == 16, "Sixteen native and historical method-cohort rows")
    evidence.check(sum(row["absolute_phase_identified"] for row in summaries) == 8,
                   "Only ClockVAE and Tempo have native absolute metrics")
    evidence.check(all(row["absolute_error_h"] is None for row in cells if row["method"] in ("cyclum", "cyclops")),
                   "No arbitrary-origin absolute errors")
    output.mkdir(parents=True, exist_ok=False)
    code = output / "code"
    code.mkdir()
    shutil.copy2(Path(__file__), code / Path(__file__).name)
    template = Path(__file__).with_name("REPORT_ZH_TEMPLATE.md")
    shutil.copy2(template, code / template.name)
    for name, rows in (("summary.csv", summaries), ("per_cell.csv", cells), ("bootstrap_draws.csv", draws),
                       ("metrics_by_ct_zt.csv", groups), ("archived_metrics.csv", archived),
                       ("old_vs_native.csv", comparisons)):
        write_csv(output / name, rows)
    write_json(output / "archived_metrics.json", archived_json)
    table = "\n".join("| " + " | ".join((LABELS[row["method"]], str(row["cells"]),
        f'{row["all_mae_h"]:.4f}' if row["all_mae_h"] is not None else "NA")) + " |" for row in summaries)
    (output / "RESULTS_ZH.md").write_text(template.read_text(encoding="utf-8").replace("{{RESULT_TABLE}}", table), encoding="utf-8")
    outputs = [evidence.record(path) for path in sorted(output.rglob("*")) if path.is_file()]
    write_json(output / "identity_index.json", dict(files=list(evidence.files.values())))
    acceptance = dict(status="NATIVE_ABSOLUTE_EVALUATION_COMPLETE_FOUR_METHOD_CLOCK_PROTOCOL_PENDING",
        created_at=datetime.now(timezone.utc).isoformat(), methods=METHODS, cohorts=COHORTS,
        native_method_cohort_rows=16, native_absolute_rows=8, absolute_origin_unidentified_rows=8,
        per_cell_rows=len(cells), bootstrap_draw_rows=len(draws), checks=evidence.checks,
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, strata="cell_type_id x sample_zt", scope="conditional cell resampling; not independent model or biological replicates"),
        execution=dict(training_started=False, truth_alignment_applied=False, sample_zt_alignment_applied=False,
                       original_gate_modified=False, old_project_implementations_reactivated=False),
        source_code=evidence.record(Path(__file__)), output_artifacts=outputs,
        figure_review="PENDING_SEPARATE_FIGURE_BUNDLE", authority_replaced=False,
        four_method_absolute_comparison="PENDING_CLOCK_ORIENTATION_PROTOCOL", author_decision="HOLD_FOR_AUTHOR_DECISION")
    write_json(output / "acceptance.json", acceptance)
    print(json.dumps(dict(status=acceptance["status"], output=str(output), checks=len(evidence.checks),
                         identities=len(evidence.files), rows=len(summaries)), indent=2))


def main():
    parser = argparse.ArgumentParser(description="Evaluate only identified native absolute phases.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
