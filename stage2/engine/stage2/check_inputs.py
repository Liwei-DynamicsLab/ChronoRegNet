"""Stage 2 read-only input preflight.

Device B PowerShell historical transcript (not executable):
The PUBLIC_PATH_INDEX IDs below identify registered Device B historical paths.
This transcript cannot run: the input resources lack a public acquisition route.
Use verified local inputs and the parameterized CLI for any new Device B run.

python -u "public-path-index:P0181" `
  --rna_expression "public-path-index:P0182" `
  --gene_names "public-path-index:P0183" `
  --phase "public-path-index:P0184" `
  --phase_unit hours `
  --cell_type "public-path-index:P0185" `
  --condition "public-path-index:P0186" `
  --batch "public-path-index:P0187" `
  --log_library_size "public-path-index:P0188" `
  --skeleton "public-path-index:P0189" `
  --only_cell_type CT1 --candidate_prior A_kg_raw --candidate_top_k 20 --n_forward 3 --max_phase_gap 0.5235987756 `
  --device cuda `
  --report "public-path-index:P0190"
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from stage2.input_identity import verify_handoff

from stage2.sde_model import (candidate_edges, load_skeleton_with_prior,
                       optimal_transport_pairs, phase_moments,
                       top_k_per_target, radians)


def _align(path, n, mask=None, strings=False, required=True):
    if path is None:
        if required:
            raise ValueError("required aligned input is missing")
        return None
    values = np.load(path, allow_pickle=strings)
    if values.ndim != 1:
        raise ValueError(f"Aligned input must be one-dimensional: {path}")
    if len(values) == n:
        return values
    if mask is not None and len(values) == len(mask) and int(mask.sum()) == n:
        return values[mask]
    raise ValueError(f"Cannot align {path}: rows={len(values)}, expected={n}")


def _duplicates(values):
    unique, count = np.unique(values, return_counts=True)
    return unique[count > 1]


def _device(requested):
    try:
        import torch
    except Exception as exc:
        if requested == "cpu":
            return {"requested": requested, "torch_importable": False, "warning": str(exc)}
        raise RuntimeError(f"Torch/device check failed: {exc}") from exc
    cuda = bool(torch.cuda.is_available())
    if requested.startswith("cuda") and not cuda:
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    resolved = ("cuda" if cuda else "cpu") if requested == "auto" else requested
    result = {"requested": requested, "resolved": resolved,
              "torch_version": torch.__version__, "cuda_available": cuda}
    if resolved.startswith("cuda"):
        index = torch.device(resolved).index or 0
        props = torch.cuda.get_device_properties(index)
        result.update(cuda_device_index=index, cuda_device_name=props.name,
                      cuda_total_memory_gib=round(props.total_memory / 2**30, 3))
    return result


def _gt(path, candidates):
    if path is None:
        return None
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("ground-truth CSV has no rows")
    names = {x.lower(): x for x in rows[0]}
    tf = next((names[x] for x in ("tf", "regulator", "source") if x in names), None)
    target = next((names[x] for x in ("target", "gene", "target_gene") if x in names), None)
    if tf is None or target is None:
        raise ValueError("GT requires TF/regulator/source and target/gene/target_gene")
    truth = {(str(row[tf]), str(row[target])) for row in rows}
    covered = truth & candidates
    return {"n_gt_edges": len(truth), "n_gt_in_candidate_universe": len(covered),
            "candidate_coverage": len(covered) / len(truth)}


def check(args):
    required = (args.rna_expression, args.gene_names, args.phase, args.phase_kappa,
                args.cell_type,
                args.log_library_size, args.skeleton)
    missing = [str(p) for p in required if p is None or not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("Missing required inputs: " + ", ".join(missing))
    x = np.load(args.rna_expression, mmap_mode="r")
    genes = np.load(args.gene_names, allow_pickle=True).astype(str).reshape(-1)
    if x.ndim != 2 or x.shape[1] != len(genes):
        raise ValueError(f"RNA shape {x.shape} does not match gene axis ({len(genes)})")
    duplicate = _duplicates(genes)
    if len(duplicate):
        raise ValueError(f"RNA gene names are duplicated, e.g. {duplicate[:10].tolist()}")
    if not np.isfinite(x).all():
        raise ValueError("RNA contains NaN or infinite values")
    n = x.shape[0]
    keep = None if args.keep_mask is None else np.load(args.keep_mask)
    if keep is not None and (keep.ndim != 1 or keep.dtype != np.bool_):
        raise ValueError("keep_mask must be a one-dimensional boolean array")
    _, _, identity = verify_handoff(args, n, keep)
    raw_phase = _align(args.phase, n, keep)
    phase_kappa = _align(args.phase_kappa, n, keep)
    cell_type = _align(args.cell_type, n, keep, True).astype(str)
    condition = _align(args.condition, n, keep, True, False)
    condition = np.repeat("single_condition", n) if condition is None else condition.astype(str)
    batch = _align(args.batch, n, keep, True, False)
    loglib = _align(args.log_library_size, n, keep)
    if (not np.isfinite(raw_phase.astype(float)).all()
            or not np.isfinite(phase_kappa.astype(float)).all()
            or not np.isfinite(loglib.astype(float)).all()):
        raise ValueError("phase, kappa, or log-library size contains NaN/infinite values")
    if np.any(phase_kappa.astype(float) < 0):
        raise ValueError("phase kappa must be non-negative")
    numeric_phase = raw_phase.astype(float)
    upper = 24.0 if args.phase_unit == "hours" else 2 * np.pi
    if np.any(numeric_phase < 0) or np.any(numeric_phase >= upper):
        raise ValueError(f"{args.phase_unit} phase must satisfy 0 <= phase < {upper}")
    phase = radians(numeric_phase, args.phase_unit)

    tf_names, skeleton_genes, full_skeleton, prior = load_skeleton_with_prior(
        args.skeleton, args.candidate_prior)
    skeleton = top_k_per_target(full_skeleton, prior, args.candidate_top_k,
                                tf_names=tf_names, gene_names=skeleton_genes)
    if len(_duplicates(tf_names)) or len(_duplicates(skeleton_genes)):
        raise ValueError("Skeleton TF/gene axis contains duplicates")
    if full_skeleton.shape != (len(tf_names), len(skeleton_genes)):
        raise ValueError("Skeleton shape disagrees with its axes")
    if not np.array_equal(genes, skeleton_genes):
        raise ValueError("RNA and skeleton gene axes must match exactly and in order")
    missing_tf = sorted(set(tf_names) - set(genes))
    if missing_tf:
        raise ValueError(f"{len(missing_tf)} skeleton TFs lack expression, e.g. {missing_tf[:10]}")
    edge_tf, edge_gene, self_edges = candidate_edges(skeleton, tf_names, genes)
    if not len(edge_tf):
        raise ValueError("No candidate edges remain after self-edge removal")
    candidates = None if args.ground_truth_csv is None else {(tf_names[t],genes[g]) for t,g in zip(edge_tf,edge_gene)}
    full_edge_tf,full_edge_gene,full_self_edges=candidate_edges(full_skeleton,tf_names,genes)
    full_candidates = (None if args.ground_truth_csv is None else
                       {(tf_names[t],genes[g]) for t,g in zip(full_edge_tf,full_edge_gene)})

    full_counts = np.bincount(full_edge_gene, minlength=len(genes))
    candidate_counts = np.bincount(edge_gene, minlength=len(genes))
    eligible = full_counts >= args.candidate_top_k
    exact_top_k = int(np.sum(candidate_counts[eligible] == args.candidate_top_k)) if np.any(eligible) else 0

    all_units = sorted(set(zip(cell_type, condition)))
    selected = [(ct, cond) for ct, cond in all_units
                if (args.only_cell_type is None or ct == args.only_cell_type)
                and (args.only_condition is None or cond == args.only_condition)]
    if not selected:
        raise ValueError(f"Unit filters matched nothing; available={all_units}")
    units = []
    for ct, cond in selected:
        take = (cell_type == ct) & (condition == cond)
        phase_features = phase_moments(phase[take], phase_kappa[take])
        source, _, delta, weight, transport = optimal_transport_pairs(
            phase[take], phase_features, n_forward=args.n_forward,
            min_gap=args.min_phase_gap, max_gap=args.max_phase_gap,
            n_anchors=args.ot_anchors, epsilon=args.ot_epsilon,
            tolerance=args.ot_tolerance, max_iter=args.ot_max_iter,
            empty_source_policy=args.ot_empty_source_policy)
        sums = np.bincount(source, weights=weight, minlength=int(take.sum()))
        skipped_anchors = [
            row["anchor"] for row in transport
            if row["status"] == "skipped_empty_source"
        ]
        processed_transport = [
            row for row in transport if row["status"] in ("processed", "processed_with_skipped_sources")
        ]
        units.append({"cell_type": ct, "condition": cond, "n_observations": int(take.sum()),
                      "n_ot_pairs": len(source),
                      "source_pair_coverage": float((sums > 0).mean()),
                      "ot_empty_source_policy": args.ot_empty_source_policy,
                      "n_skipped_empty_source_anchors": len(skipped_anchors),
                      "skipped_empty_source_anchors": skipped_anchors,
                      "phase_unique": int(np.unique(phase[take]).size),
                      "phase_gap_min": float(delta.min()), "phase_gap_max": float(delta.max()),
                      "sinkhorn_marginal_error_max": max(
                          row["sinkhorn_marginal_error"]
                          for row in processed_transport)})
    report = {"status": "PASS", "ot_preflight_scope": "phase support only; expression-PCA transport is checked during fitting",
              "rna_shape": list(x.shape), "rna_dtype": str(x.dtype),
              "rna_min": float(np.min(x)), "rna_max": float(np.max(x)),
              "n_cell_types": int(np.unique(cell_type).size),
              "n_conditions": int(np.unique(condition).size),
              "n_batches": None if batch is None else int(np.unique(batch).size),
              "phase_unit": args.phase_unit, "units": units,
              "phase_kappa": {
                  "minimum": float(np.min(phase_kappa)),
                  "median": float(np.median(phase_kappa)),
                  "maximum": float(np.max(phase_kappa)),
              },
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
              "skeleton": {"n_tf": len(tf_names), "n_gene": len(genes),
                           "raw_nonzero": int(full_skeleton.nnz),
                           "candidate_prior": args.candidate_prior,
                           "candidate_top_k": args.candidate_top_k,
                           "candidate_edges_before_top_k": int(full_skeleton.nnz), "self_edges_removed": int(full_self_edges),
                           "candidate_edges": len(edge_tf),
                           "eligible_targets_for_top_k": int(np.sum(eligible)),
                           "targets_with_exact_top_k": exact_top_k,
                           "candidate_count_min": int(candidate_counts.min()),
                           "candidate_count_median": float(np.median(candidate_counts)),
                           "candidate_count_max": int(candidate_counts.max()),
                           "candidate_density": len(edge_tf) / (len(tf_names) * len(genes)),
                           "tf_expression_coverage": 1.0,
                           "target_genes_with_candidates": int(np.unique(edge_gene).size)},
              "ground_truth_before_top_k":_gt(args.ground_truth_csv,full_candidates),
              "ground_truth_after_top_k":_gt(args.ground_truth_csv,candidates),
              "device": _device(args.device)}
    report["input_identity"] = identity
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.report.with_suffix(args.report.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(args.report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def add_arguments(parser):
    for name in ("rna_expression", "gene_names", "phase", "phase_kappa",
                 "cell_type", "skeleton", "cell_ids", "transfer_manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("keep_mask", "log_library_size", "batch", "condition", "ground_truth_csv"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--phase_unit", choices=("radians", "hours"), default="radians")
    parser.add_argument("--n_forward", type=int, default=3)
    parser.add_argument("--min_phase_gap", type=float, default=np.pi / 12)
    parser.add_argument("--max_phase_gap", type=float, default=np.pi / 6)
    parser.add_argument("--phase_kernel", type=float, default=10.0)
    parser.add_argument("--ot_anchors", type=int, default=24)
    parser.add_argument("--ot_epsilon", type=float, default=.1)
    parser.add_argument("--ot_tolerance", type=float, default=1e-6)
    parser.add_argument("--ot_max_iter", type=int, default=1000)
    parser.add_argument("--ot_empty_source_policy", choices=("error", "skip_record"),
                        default="error")
    parser.add_argument("--only_cell_type")
    parser.add_argument("--candidate_prior", choices=("A_kg", "A_kg_raw"), default="A_kg_raw")
    parser.add_argument("--candidate_top_k", type=int, default=20)
    parser.add_argument("--only_condition")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--report", type=Path)
    return parser


def main():
    parser = add_arguments(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    if args.log_library_size is None:
        parser.error("--log_library_size from pre-jitter pooled counts is required")
    check(args)


if __name__ == "__main__":
    main()
