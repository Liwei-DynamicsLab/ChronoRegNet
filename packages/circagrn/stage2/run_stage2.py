"""Canonical Stage 2 entry point: Module A then Module B per cell-type/condition unit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

# PyTorch must load before NumPy/MKL on Windows to avoid intermittent DLL
# initialization failures when Stage2 units are launched in fresh processes.
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from chronoregnet_runtime.execution import guarded_stage, mark_started
from chronoregnet_runtime.progress import add_progress_arguments, build_reporter

from stage2 import module_a, module_b, check_inputs
from stage2.input_identity import verify_handoff


def _log(message):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def _detail_log(args, message):
    if args.console_detail == "verbose":
        _log(message)


def _align(path, n, mask, allow_pickle=False):
    if path is None:
        return None
    values = np.load(path, allow_pickle=allow_pickle)
    if values.ndim != 1:
        raise ValueError(f"Aligned input must be one-dimensional: {path}")
    if len(values) == n:
        return values
    if mask is not None and len(values) == len(mask) and int(mask.sum()) == n:
        return values[mask]
    raise ValueError(f"Cannot align {path}: rows={len(values)}, expected={n}")


def _module_a_complete(path):
    return all((path / name).exists() for name in
               ("technical_corrected_expression.npy", "gene_names.npy", "module_a_meta.json"))


def _save_input(path, values):
    values = np.asarray(values)
    if path.exists():
        saved = np.load(path, allow_pickle=True)
        if saved.dtype != values.dtype or not np.array_equal(saved, values):
            raise ValueError(f"existing unit input differs: {path}")
        return
    np.save(path, values)


def run(args):
    check_inputs.check(args)
    if args.dry_run:
        return
    return _run(args)


@guarded_stage("args.output_root", "Stage2 runner")
def _run(args):
    expression = np.load(args.rna_expression, mmap_mode="r")
    genes = np.load(args.gene_names, allow_pickle=True).astype(str)
    if expression.ndim != 2 or expression.shape[1] != len(genes):
        raise ValueError("RNA matrix and gene axis do not match")
    n = len(expression)
    mask = None if args.keep_mask is None else np.load(args.keep_mask)
    cell_ids, pool_members, identity = verify_handoff(args, n, mask)
    phase = _align(args.phase, n, mask)
    phase_kappa = _align(args.phase_kappa, n, mask)
    cell_type = _align(args.cell_type, n, mask, True).astype(str)
    condition = _align(args.condition, n, mask, True)
    condition = np.repeat("single_condition", n) if condition is None else condition.astype(str)
    batch = _align(args.batch, n, mask, True)
    log_library = _align(args.log_library_size, n, mask)
    if log_library is None:
        raise ValueError("--log_library_size from pre-jitter pooled counts is required")
    root = args.output_root
    if root.exists() and any(root.iterdir()) and not args.resume:
        raise FileExistsError("Stage2 output is not empty; use a verified resume")
    root.mkdir(parents=True, exist_ok=True)
    mark_started(root)
    reporter = build_reporter(args, root, device=sys.platform)
    reporter.start_step(1, "Stage2 input check", message="loading pooled observations and frozen skeleton")
    runtime_environment = {
        "MKL_THREADING_LAYER": os.environ.get("MKL_THREADING_LAYER"),
    }
    all_units = sorted(set(zip(cell_type, condition)))
    selected = [(idx, ct, cond) for idx, (ct, cond) in enumerate(all_units)
                if (args.only_cell_type is None or ct == args.only_cell_type)
                and (args.only_condition is None or cond == args.only_condition)]
    if not selected:
        raise ValueError(f"Unit filters matched nothing; available units: {all_units}")
    reporter.complete_step(f"selected units={len(selected)}/{len(all_units)}")
    _detail_log(args, f"detected_conditions={sorted(set(condition))}")
    _detail_log(args, f"inference_units={[f'{ct}|{cond}' for _,ct,cond in selected]}")
    manifest_path = root / "manifest.json"; completed_units = []
    _detail_log(args, f"selected_units={len(selected)}/{len(all_units)} observations={n} genes={len(genes)} resume={args.resume}")
    _detail_log(args, f"runtime_environment={runtime_environment}")
    for position, (unit_index, ct, cond) in enumerate(selected, 1):
        take = (cell_type == ct) & (condition == cond)
        tag = hashlib.sha1(f"{ct}|{cond}".encode()).hexdigest()[:10]
        unit = root / f"unit_{unit_index:03d}_{tag}"
        if unit.exists() and not args.resume:
            raise FileExistsError(f"unit output exists: {unit}; use a verified resume or a new directory")
        inputs = unit / "input"; inputs.mkdir(parents=True, exist_ok=True)
        expression_path = inputs / "expression.npy"
        phase_path = inputs / "phase.npy"
        phase_kappa_path = inputs / "phase_kappa.npy"
        genes_path = inputs / "genes.npy"
        _save_input(expression_path, np.asarray(expression[take], np.float32))
        _save_input(phase_path, phase[take])
        _save_input(phase_kappa_path, phase_kappa[take])
        _save_input(genes_path, genes)
        _save_input(inputs / "cell_ids.npy", cell_ids[take])
        _save_input(inputs / "pool_members.npy", pool_members[take])
        loglib_path = batch_path = None
        if log_library is not None:
            loglib_path = inputs / "log_library_size.npy"; _save_input(loglib_path, log_library[take])
        if batch is not None:
            batch_path = inputs / "batch.npy"; _save_input(batch_path, batch[take])
        _save_input(inputs / "cell_type.npy", cell_type[take])
        _save_input(inputs / "condition.npy", condition[take])
        (inputs / "unit_metadata.json").write_text(json.dumps({
            "unit_index": unit_index, "cell_type": ct, "condition": cond,
            "n_observations": int(take.sum()), "input_identity": identity,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        module_a_dir = unit / "module_a"
        _detail_log(args, f"unit={position}/{len(selected)} index={unit_index} cell_type={ct} condition={cond} n={int(take.sum())}")
        reporter.start_step(
            2,
            "Stage2 unit preparation",
            total=len(selected),
            message=f"unit {position}/{len(selected)}: {ct}|{cond}",
        )
        reporter.update(position, message=f"prepared unit {position}/{len(selected)}: {ct}|{cond}")
        reporter.start_step(
            3,
            f"Stage2 Module A | {ct}|{cond}",
            total=int(np.ceil(len(genes) / args.gene_chunk_size)),
            message=f"unit {position}/{len(selected)}; gene chunk size={args.gene_chunk_size}",
        )
        module_a.run_module_a(
            expression_path, genes_path, module_a_dir,
            log_library_size_path=loglib_path, batch_path=batch_path,
            chunk_size=args.gene_chunk_size, resume=args.resume,
            cell_ids_path=inputs / "cell_ids.npy",
            progress_callback=lambda completed, total: reporter.update(
                completed, total=total, message=f"unit {position}/{len(selected)} technical correction"
            ),
        )
        reporter.complete_step("Module A complete")
        _detail_log(args, "Module A validated and complete")
        module_b_dir = unit / "module_b"
        reporter.start_step(
            4,
            f"Stage2 Module B | {ct}|{cond}",
            total=args.epochs,
            message=f"unit {position}/{len(selected)}; candidate top-K={args.candidate_top_k}",
        )
        module_b.fit(phase_path, args.skeleton, module_a_dir, module_b_dir,
                     phase_unit=args.phase_unit, phase_kappa_path=phase_kappa_path,
                     jitter_sigma=args.jitter_sigma,
                     candidate_prior=args.candidate_prior,
                     candidate_top_k=args.candidate_top_k,
                     ridge_lambda=args.ridge_lambda, group_lambda=args.group_lambda,
                     n_forward=args.n_forward, min_phase_gap=args.min_phase_gap,
                     max_phase_gap=args.max_phase_gap,
                     phase_kernel=args.phase_kernel,
                     pca_components=args.pca_components,
                     pca_max_features=args.pca_max_features,
                     ot_anchors=args.ot_anchors, ot_epsilon=args.ot_epsilon,
                     ot_tolerance=args.ot_tolerance, ot_max_iter=args.ot_max_iter,
                     ot_empty_source_policy=args.ot_empty_source_policy,
                     epochs=args.epochs, lr=args.lr,
                     batch_size=args.batch_size, gene_chunk_size=args.gene_chunk_size,
                     seed=args.seed + unit_index, device=args.device,
                     resume=args.resume and (module_b_dir / "latest.pt").exists(),
                     checkpoint_interval=args.checkpoint_interval, log_interval=args.log_interval,
                     variance_floor=args.variance_floor,
                     console_detail=args.console_detail,
                     progress_callback=lambda completed, total, record: reporter.update(
                         completed,
                         total=total,
                         message=(
                             f"unit {position}/{len(selected)}"
                             if args.console_detail == "progress" else
                             f"unit {position}/{len(selected)}; epoch NLL={record['global_transition_nll']:+.3e}"
                         ),
                     ))
        reporter.complete_step("Module B complete")
        completed_units.append({"unit_index": unit_index, "cell_type": ct, "condition": cond,
                                "n": int(take.sum()), "directory": str(unit), "status": "complete"})
        manifest = {"model": "cell_type_x_condition_continuous_periodic_stochastic_grn",
                    "canonical_runner": "run_stage2.py", "status": "complete" if position == len(selected) else "running",
                    "jitter_is_training_observation": True, "random_cell_split": False,
                    "candidate_prior": args.candidate_prior, "candidate_top_k": args.candidate_top_k,
                    "ridge_lambda": args.ridge_lambda,
                    "group_lambda": args.group_lambda,
                    "target_total_epochs": args.epochs,
                    "training_partition": "all_profiles_no_validation_split",
                    "checkpoint_policy": f"epoch_{args.epochs}_requested_endpoint; best_train_nll_diagnostic_only",
                    "console_detail": args.console_detail,
                    "phase_transition_band_rad": {
                        "minimum": args.min_phase_gap,
                        "maximum": args.max_phase_gap,
                    },
                    "ot": {
                        "n_anchors": args.ot_anchors,
                        "empty_source_policy": args.ot_empty_source_policy,
                        "epsilon": args.ot_epsilon,
                        "tolerance": args.ot_tolerance,
                        "max_iter": args.ot_max_iter,
                    },
                    "runtime_environment": runtime_environment,
                    "unit_filters": {"cell_type": args.only_cell_type, "condition": args.only_condition},
                    "units": completed_units}
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(manifest_path); _detail_log(args, f"unit={position}/{len(selected)} complete")
    reporter.start_step(5, "Stage2 result manifest", message="finalizing unit manifest")
    _detail_log(args, f"Stage 2 complete: {manifest_path}")
    reporter.complete_step("all selected units complete")
    reporter.complete("Stage2 completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rna_expression", "gene_names", "phase", "phase_kappa",
                 "cell_type", "skeleton", "output_root", "cell_ids", "transfer_manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("keep_mask", "log_library_size", "batch", "condition"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--phase_unit", choices=("radians", "hours"), default="radians")
    parser.add_argument("--jitter_sigma", type=float, default=.1)
    parser.add_argument("--candidate_prior", choices=("A_kg", "A_kg_raw"), default="A_kg_raw")
    parser.add_argument("--candidate_top_k", type=int, default=20)
    parser.add_argument("--ridge_lambda", type=float, default=0.)
    parser.add_argument("--group_lambda", type=float, default=10.)
    parser.add_argument("--n_forward", type=int, default=3)
    parser.add_argument("--min_phase_gap", type=float, default=np.pi / 12)
    parser.add_argument("--max_phase_gap", type=float, default=np.pi / 6)
    parser.add_argument("--phase_kernel", type=float, default=10.)
    parser.add_argument("--pca_components", type=int, default=16)
    parser.add_argument("--pca_max_features", type=int, default=512)
    parser.add_argument("--ot_anchors", type=int, default=24)
    parser.add_argument("--ot_epsilon", type=float, default=.1)
    parser.add_argument("--ot_tolerance", type=float, default=1e-6)
    parser.add_argument("--ot_max_iter", type=int, default=1000)
    parser.add_argument("--ot_empty_source_policy", choices=("error", "skip_record"),
                        default="error")
    parser.add_argument("--variance_floor", type=float, default=1e-6)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--gene_chunk_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint_interval", type=int, default=1)
    parser.add_argument("--log_interval", type=int, default=1)
    parser.add_argument(
        "--console-detail", choices=("progress", "verbose"), default="progress",
        help="Terminal detail only; progress keeps full JSONL/checkpoints but hides per-epoch lines.",
    )
    parser.add_argument("--only_cell_type")
    parser.add_argument("--only_condition")
    parser.add_argument("--dry_run", action="store_true")
    add_progress_arguments(parser)
    parser.add_argument("--allow_smoke_epochs", action="store_true",
                        help="Allow <500 epochs for isolated tests only")
    parser.add_argument("--ground_truth_csv", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.epochs < 500 and not args.allow_smoke_epochs:
        parser.error("formal Stage2 requires --epochs >= 500")
    run(args)


if __name__ == "__main__":
    main()
