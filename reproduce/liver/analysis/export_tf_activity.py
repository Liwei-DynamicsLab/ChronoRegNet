from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SPARSITIES = (0.005, 0.01, 0.02)
LABELS = {0.005: "0p5pct", 0.01: "1pct", 0.02: "2pct"}
N_PHASE = 96


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_arrays(path: Path) -> dict[str, object]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = saved["model_state"]
    return {
        "beta0": state["beta0"].detach().cpu().numpy().astype(np.float64),
        "beta_cos": state["cos_h1"].detach().cpu().numpy().astype(np.float64),
        "beta_sin": state["sin_h1"].detach().cpu().numpy().astype(np.float64),
        "diffusion_q": (F.softplus(state["raw_q"]).detach().cpu().numpy() + 1e-6).astype(np.float64),
        "epoch": int(saved["epoch"]),
        "fingerprint": str(saved["fingerprint"]),
    }


def deterministic_top_mask(score: np.ndarray, fraction: float) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    n_keep = max(1, int(math.ceil(fraction * len(score))))
    candidate = np.argpartition(score, len(score) - n_keep)[-n_keep:]
    threshold = float(np.min(score[candidate]))
    greater = np.flatnonzero(score > threshold)
    equal = np.flatnonzero(score == threshold)
    needed = n_keep - len(greater)
    selected = np.concatenate((greater, equal[:needed]))
    if len(selected) != n_keep:
        raise AssertionError("deterministic top-fraction selection has wrong size")
    keep = np.zeros(len(score), dtype=bool)
    keep[selected] = True
    return keep


def unit_and_skeleton(run_root: Path, record: dict[str, object]) -> tuple[Path, Path]:
    result_root = run_root / "results" / f"{int(record['order']):02d}_{record['slug']}"
    units = sorted(result_root.glob("unit_*"))
    if len(units) != 1:
        raise RuntimeError(f"Expected one unit under {result_root}; found {len(units)}")
    return units[0], run_root / str(record["relative_path"])


def open_writer(path: Path, fields: list[str]) -> tuple[object, csv.DictWriter]:
    handle = path.open("w", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return handle, writer


def main() -> None:
    parser = argparse.ArgumentParser(description="No-training all-TF Dictys-aligned phase-wise binary activity export")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--zt-offset-h", type=float, default=0.0)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite {output_root}")
    output_root.mkdir(parents=True)

    contract_path = run_root / "CT_SPECIFIC_SKELETON_CONTRACT.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8-sig"))
    if contract["candidate_top_k"] != 20 or contract["phase_window_skeleton"] is not False:
        raise AssertionError("Unexpected candidate-skeleton contract")

    phase_path = output_root / "all_tf_phasewise_binary_activity.csv"
    edge_path = output_root / "q2_ever_retained_edge_coefficients.csv"
    phase_fields = [
        "cell_type", "tf", "tf_index", "phase_index", "phase_hour", "zt_hour",
        "sparsity", "sparsity_percent", "global_eligible_edges", "global_retained_edges",
        "fitted_outdegree", "activity_estimable", "target_count",
        "positive_target_count", "negative_target_count", "activity_log2_target_count_plus_1",
    ]
    edge_fields = [
        "cell_type", "tf", "target", "edge_index", "tf_index", "target_gene_index",
        "mesor", "cosine", "sine", "amplitude", "cycle_rms", "abs_peak_phase_h",
        "abs_peak_zt_h", "abs_peak_sign", "sign_changes_over_cycle",
        "fitted_tf_outdegree", "retention_fraction_0p5pct",
        "retention_fraction_1pct", "retention_fraction_2pct",
    ]
    phase_handle, phase_writer = open_writer(phase_path, phase_fields)
    edge_handle, edge_writer = open_writer(edge_path, edge_fields)
    source_rows: list[dict[str, object]] = []
    inventory_rows: list[dict[str, object]] = []
    phase_row_count = 0
    edge_row_count = 0
    theta = np.linspace(0.0, 2.0 * np.pi, N_PHASE, endpoint=False)
    phase_hours = np.arange(N_PHASE, dtype=np.float64) * 24.0 / N_PHASE
    zt_hours = np.mod(phase_hours + float(args.zt_offset_h), 24.0)

    try:
        records = sorted(contract["cell_types"], key=lambda item: int(item["order"]))
        for position, record in enumerate(records, start=1):
            cell_type = str(record["name"])
            print(f"[{position}/{len(records)}] {cell_type}: loading epoch-500 state", flush=True)
            unit, skeleton_path = unit_and_skeleton(run_root, record)
            checkpoint_path = unit / "module_b" / "latest.pt"
            archive_path = unit / "module_b" / "sde_parameters.npz"
            for role, path in (("latest.pt", checkpoint_path), ("sde_parameters.npz", archive_path), ("skeleton_integrated.npz", skeleton_path)):
                if not path.is_file():
                    raise FileNotFoundError(path)
                source_rows.append({"cell_type": cell_type, "role": role, "path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)})

            arrays = checkpoint_arrays(checkpoint_path)
            if arrays["epoch"] != 500:
                raise AssertionError(f"{cell_type}: latest.pt is not epoch 500")
            archive = np.load(archive_path, allow_pickle=False)
            for key, expected in (("beta_e0", arrays["beta0"]), ("fourier_cos", arrays["beta_cos"]), ("fourier_sin", arrays["beta_sin"])):
                if not np.array_equal(archive[key], expected):
                    raise AssertionError(f"{cell_type}: latest.pt differs from {key}")
            if not np.allclose(archive["diffusion_variance"], arrays["diffusion_q"], rtol=1e-5, atol=1e-7):
                raise AssertionError(f"{cell_type}: latest.pt diffusion differs from archive")

            skeleton = np.load(skeleton_path, allow_pickle=True)
            tf_names = skeleton["tf_names"].astype(str)
            gene_names = skeleton["gene_names"].astype(str)
            edge_tf = archive["edge_tf_indices"].astype(np.int64)
            edge_gene = archive["edge_gene_indices"].astype(np.int64)
            tf_gene = archive["tf_gene_indices"].astype(np.int64)
            tf_scale = archive["tf_scale"].astype(np.float64)
            edge_pairs = np.column_stack((edge_tf, edge_gene))
            if len(np.unique(edge_pairs, axis=0)) != len(edge_pairs):
                raise AssertionError(f"{cell_type}: duplicate TF-target pairs")
            if len(edge_tf) != int(record["top20_edges"]):
                raise AssertionError(f"{cell_type}: fitted edge count differs from skeleton contract")

            q = np.asarray(arrays["diffusion_q"], dtype=np.float64)
            scale_factor = np.sqrt(q[tf_gene[edge_tf]] / q[edge_gene]) / tf_scale[edge_tf]
            coef = np.column_stack((arrays["beta0"], arrays["beta_cos"], arrays["beta_sin"])) * scale_factor[:, None]
            n_tf = len(tf_names)
            fitted_outdegree = np.bincount(edge_tf, minlength=n_tf).astype(np.int64)
            retention = {fraction: np.zeros(len(edge_tf), dtype=np.uint8) for fraction in SPARSITIES}
            target_counts = {fraction: np.zeros((N_PHASE, n_tf), dtype=np.int32) for fraction in SPARSITIES}
            positive_counts = {fraction: np.zeros((N_PHASE, n_tf), dtype=np.int32) for fraction in SPARSITIES}
            negative_counts = {fraction: np.zeros((N_PHASE, n_tf), dtype=np.int32) for fraction in SPARSITIES}

            for phase_index, angle in enumerate(theta):
                weights = coef[:, 0] + coef[:, 1] * np.cos(angle) + coef[:, 2] * np.sin(angle)
                abs_weights = np.abs(weights)
                for fraction in SPARSITIES:
                    keep = deterministic_top_mask(abs_weights, fraction)
                    retention[fraction] += keep.astype(np.uint8)
                    selected = np.flatnonzero(keep)
                    selected_tf = edge_tf[selected]
                    target_counts[fraction][phase_index] = np.bincount(selected_tf, minlength=n_tf)
                    positive = selected[weights[selected] > 0]
                    negative = selected[weights[selected] < 0]
                    positive_counts[fraction][phase_index] = np.bincount(edge_tf[positive], minlength=n_tf)
                    negative_counts[fraction][phase_index] = np.bincount(edge_tf[negative], minlength=n_tf)

            for fraction in SPARSITIES:
                global_retained = int(math.ceil(fraction * len(edge_tf)))
                for phase_index in range(N_PHASE):
                    for tf_index, tf in enumerate(tf_names):
                        count = int(target_counts[fraction][phase_index, tf_index])
                        phase_writer.writerow({
                            "cell_type": cell_type,
                            "tf": tf,
                            "tf_index": tf_index,
                            "phase_index": phase_index,
                            "phase_hour": phase_hours[phase_index],
                            "zt_hour": zt_hours[phase_index],
                            "sparsity": fraction,
                            "sparsity_percent": fraction * 100.0,
                            "global_eligible_edges": len(edge_tf),
                            "global_retained_edges": global_retained,
                            "fitted_outdegree": int(fitted_outdegree[tf_index]),
                            "activity_estimable": bool(fitted_outdegree[tf_index] > 0),
                            "target_count": count,
                            "positive_target_count": int(positive_counts[fraction][phase_index, tf_index]),
                            "negative_target_count": int(negative_counts[fraction][phase_index, tf_index]),
                            "activity_log2_target_count_plus_1": float(np.log2(count + 1.0)),
                        })
                        phase_row_count += 1

            q2_indices = np.flatnonzero(retention[0.02] > 0)
            curve = coef[q2_indices, 0, None] + coef[q2_indices, 1, None] * np.cos(theta) + coef[q2_indices, 2, None] * np.sin(theta)
            peak_indices = np.argmax(np.abs(curve), axis=1)
            sign_min = np.min(curve, axis=1)
            sign_max = np.max(curve, axis=1)
            for local, edge_index in enumerate(q2_indices):
                peak_index = int(peak_indices[local])
                edge_writer.writerow({
                    "cell_type": cell_type,
                    "tf": tf_names[edge_tf[edge_index]],
                    "target": gene_names[edge_gene[edge_index]],
                    "edge_index": int(edge_index),
                    "tf_index": int(edge_tf[edge_index]),
                    "target_gene_index": int(edge_gene[edge_index]),
                    "mesor": float(coef[edge_index, 0]),
                    "cosine": float(coef[edge_index, 1]),
                    "sine": float(coef[edge_index, 2]),
                    "amplitude": float(np.hypot(coef[edge_index, 1], coef[edge_index, 2])),
                    "cycle_rms": float(np.sqrt(coef[edge_index, 0] ** 2 + 0.5 * (coef[edge_index, 1] ** 2 + coef[edge_index, 2] ** 2))),
                    "abs_peak_phase_h": float(phase_hours[peak_index]),
                    "abs_peak_zt_h": float(zt_hours[peak_index]),
                    "abs_peak_sign": int(np.sign(curve[local, peak_index])),
                    "sign_changes_over_cycle": bool(sign_min[local] < 0 < sign_max[local]),
                    "fitted_tf_outdegree": int(fitted_outdegree[edge_tf[edge_index]]),
                    "retention_fraction_0p5pct": float(retention[0.005][edge_index] / N_PHASE),
                    "retention_fraction_1pct": float(retention[0.01][edge_index] / N_PHASE),
                    "retention_fraction_2pct": float(retention[0.02][edge_index] / N_PHASE),
                })
                edge_row_count += 1

            inventory_rows.append({
                "cell_type": cell_type,
                "tf_axis_size": n_tf,
                "activity_estimable_tfs": int(np.count_nonzero(fitted_outdegree)),
                "eligible_edges": len(edge_tf),
                "q2_ever_retained_edges": len(q2_indices),
                "checkpoint_epoch": arrays["epoch"],
                "checkpoint_fingerprint": arrays["fingerprint"],
            })
            print(f"[{position}/{len(records)}] {cell_type}: phase_rows={phase_row_count} q2_edges={edge_row_count}", flush=True)
    finally:
        phase_handle.close()
        edge_handle.close()

    pd.DataFrame(source_rows).to_csv(output_root / "source_file_inventory_sha256.csv", index=False)
    pd.DataFrame(inventory_rows).to_csv(output_root / "cell_type_inventory.csv", index=False)
    outputs = []
    for path in sorted(output_root.glob("*.csv")):
        outputs.append({"path": path.name, "rows": sum(1 for _ in path.open("r", encoding="utf-8-sig")) - 1, "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "schema_version": "2.0",
        "status": "COMPLETE",
        "generated_at": datetime.now().astimezone().isoformat(),
        "analysis": "All-TF Dictys-aligned epoch-500 phase-wise fixed-density binary activity and q2-ever-retained edge coefficients",
        "no_training": True,
        "checkpoint": "latest.pt epoch 500 only",
        "ground_truth_used": False,
        "phase_grid_points": N_PHASE,
        "zt_offset_h": float(args.zt_offset_h),
        "sparsities": list(SPARSITIES),
        "scale_formula": "W_scaled_e(phi) = W_raw_e(phi) * sqrt(q_regulator / q_target) / tf_scale",
        "binary_network_definition": "Within each fitted cell type and phase point, retain exactly ceil(q * E) edges ranked by abs(W_scaled); ties use fitted edge index order.",
        "dictys_activity_definition": "log2(target_count + 1), where target_count is outgoing degree in the per-phase fixed-density binary network",
        "outputs": outputs,
    }
    (output_root / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "COMPLETED.json").write_text(json.dumps({"schema_version": "2.0", "status": "COMPLETE", "completed_at": datetime.now().astimezone().isoformat(), "phase_rows": phase_row_count, "q2_ever_retained_edges": edge_row_count}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "output_root": str(output_root), "phase_rows": phase_row_count, "q2_ever_retained_edges": edge_row_count}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
