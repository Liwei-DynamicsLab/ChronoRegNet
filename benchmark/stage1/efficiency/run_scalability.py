"""Prepare the current v31 Stage1 input-scale benchmark; never run a method.

The legacy efficiency workflow trained an obsolete ClockVAE implementation on
legacy data. This replacement only materializes the prespecified, nested
60/600/6000/10000-cell v31 method/evaluation splits. Formal method launches
remain manual Device A / Positron operations, so a data-preparation command
cannot accidentally start a long benchmark run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT))

from benchmark_core import (  # noqa: E402
    load_method_input,
    load_truth,
    load_gene_names,
    verify_cohort_manifest,
    require_new_directory,
    sha256_file,
    write_json,
)


DEFAULT_SIZES = (60, 600, 6_000, 10_000)
DISPLAY_METHODS = (
    ("clockvae", "ClockVAE", "frozen_checkpoint_inference"),
    ("tempo", "Tempo", "fit_plus_inference"),
    ("cyclum", "Cyclum", "fit_plus_inference"),
    ("cyclops", "CYCLOPS", "fit_plus_inference_conditional_fallback"),
)


def parse_sizes(raw: str) -> tuple[int, ...]:
    """Parse unique, strictly increasing positive input sizes."""
    try:
        sizes = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as error:
        raise ValueError("--sizes must be comma-separated integers") from error
    if not sizes or any(value < 1 for value in sizes):
        raise ValueError("--sizes must contain at least one positive integer")
    if tuple(sorted(set(sizes))) != sizes:
        raise ValueError("--sizes must be unique and strictly increasing")
    return sizes


def _strata(truth: dict[str, np.ndarray]) -> list[tuple[int, int, np.ndarray]]:
    """Return stable CT-by-ZT strata without exposing truth to any method."""
    result: list[tuple[int, int, np.ndarray]] = []
    for cell_type in sorted(int(value) for value in np.unique(truth["cell_type_id"])):
        for sample_zt in sorted(int(value) for value in np.unique(truth["sample_zt"])):
            indices = np.flatnonzero(
                (truth["cell_type_id"] == cell_type) & (truth["sample_zt"] == sample_zt)
            )
            if len(indices) == 0:
                raise ValueError(f"Empty CT-by-ZT stratum: CT{cell_type}, ZT{sample_zt}")
            result.append((cell_type, sample_zt, indices))
    return result


def _deterministic_order(
    strata: list[tuple[int, int, np.ndarray]], selection_key: int
) -> list[np.ndarray]:
    """Create one immutable within-stratum ordering for all nested cohorts."""
    ordered: list[np.ndarray] = []
    for cell_type, sample_zt, indices in strata:
        sequence = np.random.SeedSequence(
            [int(selection_key), int(cell_type) & 0xFFFFFFFF, int(sample_zt) & 0xFFFFFFFF]
        )
        ordered.append(indices[np.random.default_rng(sequence).permutation(len(indices))])
    return ordered


def _allocate_counts(
    capacities: np.ndarray,
    total: int,
    lower_bounds: np.ndarray,
) -> np.ndarray:
    """Allocate exactly ``total`` cells with deterministic largest remainders."""
    if capacities.shape != lower_bounds.shape:
        raise ValueError("capacity and lower-bound axes differ")
    if np.any(lower_bounds < 0) or np.any(lower_bounds > capacities):
        raise ValueError("invalid stratum lower bounds")
    if total < int(lower_bounds.sum()) or total > int(capacities.sum()):
        raise ValueError("requested size is incompatible with stratum capacities")

    remainder = total - int(lower_bounds.sum())
    available = capacities - lower_bounds
    if remainder == 0:
        return lower_bounds.copy()
    if remainder == int(available.sum()):
        return capacities.copy()

    exact = remainder * available.astype(np.float64) / float(available.sum())
    additions = np.floor(exact).astype(np.int64)
    missing = remainder - int(additions.sum())
    fractions = exact - additions
    # mergesort preserves the CT-by-ZT order already established by _strata for ties.
    for position in np.argsort(-fractions, kind="mergesort")[:missing]:
        additions[position] += 1
    result = lower_bounds + additions
    if int(result.sum()) != total or np.any(result > capacities):
        raise RuntimeError("stratified allocation did not satisfy its contract")
    return result


def nested_indices(
    truth: dict[str, np.ndarray], sizes: tuple[int, ...], selection_key: int
) -> dict[int, np.ndarray]:
    """Build deterministic nested indices with >=2 cells per CT-by-ZT stratum at N=60."""
    n_cells = len(truth["row_id"])
    if sizes[-1] != n_cells:
        raise ValueError(
            f"the largest requested size must equal the source cohort size ({n_cells})"
        )
    strata = _strata(truth)
    capacities = np.asarray([len(indices) for _, _, indices in strata], dtype=np.int64)
    minimum = np.full(len(strata), 2, dtype=np.int64)
    if np.any(capacities < minimum):
        raise ValueError("every CT-by-ZT stratum must contain at least two source cells")
    if sizes[0] < int(minimum.sum()):
        raise ValueError(
            f"smallest size {sizes[0]} cannot retain two cells across {len(strata)} CT-by-ZT strata"
        )

    ordered = _deterministic_order(strata, selection_key)
    result: dict[int, np.ndarray] = {}
    lower = minimum
    previous: set[int] = set()
    for size in sizes:
        counts = _allocate_counts(capacities, size, lower)
        selected = np.sort(np.concatenate([indices[:count] for indices, count in zip(ordered, counts)]))
        if len(selected) != size or len(np.unique(selected)) != size:
            raise RuntimeError("selected cell axis is invalid")
        selected_set = set(int(value) for value in selected)
        if previous and not previous <= selected_set:
            raise RuntimeError("input-scale cohorts are not nested")
        result[size] = selected
        previous = selected_set
        lower = counts
    return result


def _write_subset(
    output: Path,
    source_cohort: Path,
    method_input: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    gene_names: Path,
    indices: np.ndarray,
    selection_key: int,
) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=False)
    method_path = output / "method_input.npz"
    truth_path = output / "evaluation_truth.npz"
    subset_method = {name: values[indices] for name, values in method_input.items()}
    subset_truth = {name: values[indices] for name, values in truth.items()}
    np.savez_compressed(method_path, **subset_method)
    np.savez_compressed(truth_path, **subset_truth)
    subset_gene_names = output / "gene_names.txt"
    subset_gene_names.write_text(gene_names.read_text(encoding="utf-8"), encoding="utf-8")

    strata_rows: list[dict[str, int]] = []
    for cell_type, sample_zt, _ in _strata(subset_truth):
        strata_rows.append(
            {
                "cell_type_id": cell_type,
                "sample_zt": sample_zt,
                "n_cells": int(
                    np.sum(
                        (subset_truth["cell_type_id"] == cell_type)
                        & (subset_truth["sample_zt"] == sample_zt)
                    )
                ),
            }
        )
    if min(row["n_cells"] for row in strata_rows) < 2:
        raise RuntimeError("a materialized cohort lost its required CT-by-ZT representation")

    source_manifest = source_cohort / "input_manifest.json"
    manifest = {
        "schema_version": "stage1-input-scale-v31-1.0",
        "technical_status": "PASS",
        "cohort_role": "deterministic_nested_input_scale",
        "cells": int(len(indices)),
        "features": int(method_input["x_rna"].shape[1]),
        "selection": {
            "strategy": "nested_CT_by_ZT_stratified_without_replacement",
            "selection_key": int(selection_key),
            "selection_key_role": "fixed deterministic selection key; not a repeated experiment seed",
            "minimum_cells_per_CT_by_ZT_stratum": 2,
            "cell_axis_order": "ascending source-cohort row index after deterministic within-stratum selection",
            "strata": strata_rows,
        },
        "source_cohort": {
            "path": str(source_cohort),
            "input_manifest_sha256": sha256_file(source_manifest),
            "method_input_sha256": sha256_file(source_cohort / "method_input.npz"),
            "evaluation_truth_sha256": sha256_file(source_cohort / "evaluation_truth.npz"),
            "gene_names_sha256": sha256_file(gene_names),
        },
        "method_input_contract": {
            "truth_fields_absent": True,
            "permitted_reader": "method adapters only",
        },
        "outputs": {
            "method_input.npz": {"sha256": sha256_file(method_path)},
            "evaluation_truth.npz": {"sha256": sha256_file(truth_path)},
            "gene_names.txt": {"sha256": sha256_file(subset_gene_names)},
        },
    }
    write_json(output / "input_manifest.json", manifest)
    return {
        "cells": int(len(indices)),
        "directory": str(output),
        "method_input_sha256": manifest["outputs"]["method_input.npz"]["sha256"],
        "evaluation_truth_sha256": manifest["outputs"]["evaluation_truth.npz"]["sha256"],
        "strata": strata_rows,
    }


def materialize_nested_scale_cohorts(
    source_cohort: Path,
    output: Path,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    selection_key: int = 2026,
) -> Path:
    """Materialize immutable v31 scale cohorts and a 16-job non-executing plan."""
    source_cohort = source_cohort.resolve(strict=True)
    source_manifest = source_cohort / "input_manifest.json"
    method_path = source_cohort / "method_input.npz"
    truth_path = source_cohort / "evaluation_truth.npz"
    gene_names = source_cohort / "gene_names.txt"
    for path in (source_manifest, method_path, truth_path, gene_names):
        path.resolve(strict=True)
    verify_cohort_manifest(source_cohort)

    method_input = load_method_input(method_path)
    truth = load_truth(truth_path)
    load_gene_names(gene_names, method_input["x_rna"].shape[1])
    if method_input["row_id"].tolist() != truth["row_id"].tolist():
        raise ValueError("source method/truth row axes are not identical")
    if not np.array_equal(method_input["cell_type_id"], truth["cell_type_id"]):
        raise ValueError("source method/truth cell types differ")
    if len(method_input["row_id"]) != sizes[-1]:
        raise ValueError("largest requested size does not match the source cell axis")

    selected = nested_indices(truth, sizes, selection_key)
    output = require_new_directory(output)
    subsets: list[dict[str, object]] = []
    jobs: list[dict[str, object]] = []
    for size in sizes:
        subset = output / f"n_{size:05d}"
        record = _write_subset(
            subset,
            source_cohort,
            method_input,
            truth,
            gene_names,
            selected[size],
            selection_key,
        )
        subsets.append(record)
        for slug, display_name, run_mode in DISPLAY_METHODS:
            jobs.append(
                {
                    "n_cells": size,
                    "method_slug": slug,
                    "display_name": display_name,
                    "resource_label": (
                        "frozen-checkpoint inference"
                        if run_mode == "frozen_checkpoint_inference"
                        else "fit plus inference"
                    ),
                    "method_input": str(subset / "method_input.npz"),
                    "evaluation_truth": str(subset / "evaluation_truth.npz"),
                    "run_directory_layout": f"RUN_ROOT/N{size:05d}/{slug}",
                    "resource_profile_layout": f"RUN_ROOT/N{size:05d}/{slug}.resource",
                    "execution_status": "NOT_STARTED",
                }
            )

    write_json(
        output / "input_scale_manifest.json",
        {
            "schema_version": "stage1-input-scale-v31-1.0",
            "technical_status": "PASS",
            "scientific_status": "NOT_RUN",
            "scope": "four-method v31 input-size benchmark; not a ClockVAE training learning curve",
            "source_cohort": str(source_cohort),
            "source_input_manifest_sha256": sha256_file(source_manifest),
            "sizes": list(sizes),
            "selection_key": int(selection_key),
            "selection_key_role": "fixed deterministic selection key; not a repeated experiment seed",
            "subsets": subsets,
            "jobs": jobs,
            "execution_guard": "This script creates no model outputs and launches no method.",
        },
    )
    return output


def validate_scale_cohorts(root: Path, sizes: tuple[int, ...] = DEFAULT_SIZES) -> None:
    """Validate input isolation, exact axes, and nested membership without running a model."""
    root = root.resolve(strict=True)
    previous: set[str] = set()
    for size in sizes:
        directory = root / f"n_{size:05d}"
        verify_cohort_manifest(directory)
        method = load_method_input(directory / "method_input.npz")
        truth = load_truth(directory / "evaluation_truth.npz")
        if len(method["row_id"]) != size or method["row_id"].tolist() != truth["row_id"].tolist():
            raise ValueError(f"N={size} method/truth axes are invalid")
        current = set(str(value) for value in method["row_id"])
        if previous and not previous <= current:
            raise ValueError(f"N={size} is not nested with the preceding cohort")
        counts = [len(indices) for _, _, indices in _strata(truth)]
        if min(counts) < 2:
            raise ValueError(f"N={size} has a CT-by-ZT stratum with fewer than two cells")
        previous = current


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="materialize new no-overwrite scale cohorts")
    prepare.add_argument("--source-cohort", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--sizes", default=",".join(str(size) for size in DEFAULT_SIZES))
    prepare.add_argument("--selection-key", type=int, default=2026)
    validate = subparsers.add_parser("validate", help="validate an existing scale-cohort root")
    validate.add_argument("--root", required=True, type=Path)
    validate.add_argument("--sizes", default=",".join(str(size) for size in DEFAULT_SIZES))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sizes = parse_sizes(args.sizes)
    if args.command == "prepare":
        result = materialize_nested_scale_cohorts(
            args.source_cohort, args.output, sizes, args.selection_key
        )
        validate_scale_cohorts(result, sizes)
        print(f"Stage1 v31 input-scale cohorts: PASS -> {result}")
    else:
        validate_scale_cohorts(args.root, sizes)
        print(f"Stage1 v31 input-scale cohort validation: PASS -> {args.root}")


if __name__ == "__main__":
    main()
