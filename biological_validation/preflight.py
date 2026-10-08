"""Check the registered real-liver Stage1 input contract without training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np


INPUTS = {
    "h5ad": "stage1_input/adata_stage1_real_liver_wt_v1.h5ad",
    "gene_names": "stage1_input/gene_names.txt",
    "scalers": "stage1_input/training_only_scalers.npz",
}
FEATURES = 2000
ZT_VALUES = {2, 6, 10, 14, 18, 22}
SELECTED_CELLS = 20753
SELECTED_SPLITS = {"train": 10380, "val": 10373}
TARGET_FLOOR = -2e-6
ROUNDTRIP_LIMIT = 2e-5
CHUNK_ROWS = 256


class PreflightError(ValueError):
    pass


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise PreflightError(code)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def registered_inputs(index_path: Path) -> dict[str, dict[str, str]]:
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    _require(len(rows) == len({row["relative_path"] for row in rows}), "DUPLICATE_INDEX_PATH")
    by_path = {row["relative_path"]: row for row in rows}
    _require(all(name in by_path for name in INPUTS.values()), "MISSING_INDEX_RECORD")
    return {role: by_path[name] for role, name in INPUTS.items()}


def _verify_files(
    paths: dict[str, Path], records: dict[str, dict[str, str]]
) -> list[dict[str, object]]:
    verified = []
    for role, logical_path in INPUTS.items():
        path = paths[role]
        record = records[role]
        _require(record["relative_path"] == logical_path, "INDEX_ROLE_MISMATCH")
        _require(path.is_file(), f"MISSING_{role.upper()}")
        size = path.stat().st_size
        _require(size == int(record["size_bytes"]), f"SIZE_MISMATCH_{role.upper()}")
        observed = _sha256(path)
        _require(observed == record["sha256"].lower(), f"HASH_MISMATCH_{role.upper()}")
        verified.append(
            {"role": role, "relative_path": logical_path, "size_bytes": size, "sha256": observed}
        )
    return verified


def _integer_values(obs, name: str) -> np.ndarray:
    _require(name in obs, f"MISSING_OBS_{name.upper()}")
    values = np.asarray(obs[name])
    _require(values.dtype.kind in "iuf", f"OBS_REPRESENTATION_UNSUPPORTED_{name.upper()}")
    _require(np.isfinite(values).all(), f"NONFINITE_OBS_{name.upper()}")
    _require(np.equal(values, np.floor(values)).all(), f"NONINTEGER_OBS_{name.upper()}")
    return values.astype(np.int64)


def _check_axes(h5ad_path: Path, genes: list[str], selected: bool) -> dict[str, object]:
    try:
        adata = ad.read_h5ad(h5ad_path, backed="r")
    except Exception as exc:
        raise PreflightError("H5AD_READ_ERROR") from exc
    try:
        cells, features = adata.shape
        _require(cells > 0 and features == FEATURES, "H5AD_AXIS_MISMATCH")
        _require(adata.obs_names.is_unique, "DUPLICATE_CELL_IDS")
        _require(adata.var_names.is_unique, "DUPLICATE_H5AD_GENES")
        _require(adata.var_names.tolist() == genes, "GENE_AXIS_MISMATCH")
        obs = adata.obs
        _require("split" in obs, "MISSING_OBS_SPLIT")
        split = np.asarray(obs["split"].astype(str))
        _require(set(split) == {"train", "val"}, "SPLIT_REPRESENTATION_MISMATCH")
        splits = {label: int(np.sum(split == label)) for label in ("train", "val")}
        zt = _integer_values(obs, "ZT_num")
        _require(set(np.unique(zt)).issubset(ZT_VALUES), "INVALID_ZT")
        ct = _integer_values(obs, "ct_label")
        ct_values = np.unique(ct)
        _require(np.array_equal(ct_values, np.arange(len(ct_values))), "INVALID_CT_LABELS")
        conditions = _integer_values(obs, "condition_id")
        _require(np.array_equal(np.unique(conditions), np.array([0])), "NON_WT_CONDITION")
        if selected:
            _require(cells == SELECTED_CELLS, "SELECTED_CELL_COUNT_MISMATCH")
            _require(splits == SELECTED_SPLITS, "SELECTED_SPLIT_MISMATCH")
            _require(set(np.unique(zt)) == ZT_VALUES, "SELECTED_ZT_GROUP_MISMATCH")
            _require(len(ct_values) == 7, "SELECTED_CT_COUNT_MISMATCH")
        return {
            "cells": cells,
            "rna_features": features,
            "atac_features": FEATURES,
            "split_counts": splits,
            "zt_hours": sorted(int(value) for value in np.unique(zt)),
            "cell_type_count": len(ct_values),
            "unique_cell_ids": True,
            "gene_axis_matches": True,
        }
    finally:
        adata.file.close()


def _load_scalers(path: Path) -> dict[str, np.ndarray]:
    names = ("rna_mean", "rna_scale", "gene_activity_mean", "gene_activity_scale")
    try:
        with np.load(path, allow_pickle=False) as archive:
            _require(all(name in archive.files for name in names), "MISSING_SCALER")
            scalers = {name: np.asarray(archive[name], dtype=np.float32) for name in names}
    except PreflightError:
        raise
    except Exception as exc:
        raise PreflightError("SCALER_READ_ERROR") from exc
    for name, values in scalers.items():
        _require(values.shape == (FEATURES,), f"SCALER_AXIS_MISMATCH_{name.upper()}")
        _require(np.isfinite(values).all(), f"NONFINITE_SCALER_{name.upper()}")
        if name.endswith("scale"):
            _require((values > 0).all(), f"NONPOSITIVE_SCALER_{name.upper()}")
    return scalers


def _check_targets(
    h5ad_path: Path, scalers: dict[str, np.ndarray], cells: int
) -> dict[str, object]:
    result = {}
    try:
        with h5py.File(h5ad_path, "r") as handle:
            for modality, dataset_name, mean_name, scale_name in (
                ("rna", "X_rna_scaled", "rna_mean", "rna_scale"),
                ("atac", "X_atac_scaled", "gene_activity_mean", "gene_activity_scale"),
            ):
                _require(dataset_name in handle["obsm"], f"MISSING_MATRIX_{modality.upper()}")
                matrix = handle["obsm"][dataset_name]
                _require(
                    matrix.shape == (cells, FEATURES),
                    f"MATRIX_AXIS_MISMATCH_{modality.upper()}",
                )
                mean = scalers[mean_name]
                scale = scalers[scale_name]
                minimum = float("inf")
                max_error = 0.0
                for start in range(0, cells, CHUNK_ROWS):
                    encoded = np.asarray(matrix[start : start + CHUNK_ROWS], dtype=np.float32)
                    _require(np.isfinite(encoded).all(), f"NONFINITE_MATRIX_{modality.upper()}")
                    target = encoded * scale[None, :] + mean[None, :]
                    minimum = min(minimum, float(target.min()))
                    _require(minimum >= TARGET_FLOOR, f"NEGATIVE_TARGET_{modality.upper()}")
                    target = np.maximum(target, 0.0).astype(np.float32)
                    rebuilt = (target - mean[None, :]) / scale[None, :]
                    max_error = max(max_error, float(np.max(np.abs(rebuilt - encoded))))
                _require(max_error <= ROUNDTRIP_LIMIT, f"TARGET_ROUNDTRIP_{modality.upper()}")
                result[modality] = {
                    "minimum_pre_clip": minimum,
                    "roundtrip_max_abs_error": max_error,
                }
    except PreflightError:
        raise
    except Exception as exc:
        raise PreflightError("H5AD_MATRIX_READ_ERROR") from exc
    return result


def inspect_inputs(
    paths: dict[str, Path], records: dict[str, dict[str, str]], *, selected: bool
) -> dict[str, object]:
    files = _verify_files(paths, records)
    try:
        lines = paths["gene_names"].read_text(encoding="utf-8").splitlines()
        genes = [line.strip() for line in lines]
    except Exception as exc:
        raise PreflightError("GENE_NAMES_READ_ERROR") from exc
    _require(len(genes) == FEATURES and all(genes), "GENE_NAMES_COUNT_OR_EMPTY")
    _require(len(set(genes)) == FEATURES, "DUPLICATE_GENE_NAMES")
    axes = _check_axes(paths["h5ad"], genes, selected)
    scalers = _load_scalers(paths["scalers"])
    targets = _check_targets(paths["h5ad"], scalers, axes["cells"])
    return {
        "schema_version": "1.0",
        "status": "TECHNICAL_PREFLIGHT_ONLY",
        "selected_input_identity": selected,
        "training_started": False,
        "checkpoint_loaded": False,
        "formal_stage_visualization_pass": False,
        "next_stage_authorized": False,
        "files": files,
        "axes": axes,
        "targets": targets,
        "thresholds": {"target_floor": TARGET_FLOOR, "roundtrip_max_abs_error": ROUNDTRIP_LIMIT},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path, required=True)
    parser.add_argument("--gene-names", type=Path, required=True)
    parser.add_argument("--scalers", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    paths = {"h5ad": args.h5ad, "gene_names": args.gene_names, "scalers": args.scalers}
    try:
        _require(args.report.parent.is_dir(), "REPORT_PARENT_MISSING")
        _require(not args.report.exists(), "REPORT_ALREADY_EXISTS")
        records = registered_inputs(Path(__file__).with_name("selected_reference_files.tsv"))
        report = inspect_inputs(paths, records, selected=True)
        with args.report.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    except PreflightError as exc:
        print(f"preflight failed: {exc}", file=sys.stderr)
        return 2
    print("TECHNICAL_PREFLIGHT_ONLY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
