"""Canonical Module A: remove sequencing-depth and batch effects only.

Invoked by run_stage2.py on Device B after unit inputs have been validated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from stage2.input_identity import cell_axis
from chronoregnet_runtime.execution import guarded_stage, mark_started
from chronoregnet_runtime.progress import add_progress_arguments, build_reporter


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(8 << 20), b""):
            h.update(x)
    return h.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _align(x, n: int, mask, name: str):
    x = np.asarray(x)
    if len(x) == n:
        return x
    if mask is not None and len(x) == len(mask) and int(mask.sum()) == n:
        return x[mask]
    raise ValueError(f"{name} rows={len(x)}, expected {n}")


def design_matrix(log_library, batch=None):
    x = np.asarray(log_library, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("log_library must be a non-empty finite vector")
    mu, sd = float(x.mean()), float(x.std())
    scale = sd if sd > 1e-8 else 1.0
    cols, names = [(x - mu) / scale], ["standardized_log1p_library_size"]
    levels, reference = [], None
    if batch is not None:
        b = np.asarray(batch).astype(str)
        if b.ndim != 1 or len(b) != len(x):
            raise ValueError("batch must align with log_library")
        levels = sorted(np.unique(b).tolist())
        reference = levels[0]
        for level in levels[1:]:
            cols.append((b == level).astype(float))
            names.append(f"batch[{level}]_vs_{reference}")
    return np.column_stack(cols), names, {
        "log_library_mean": mu, "log_library_scale": scale,
        "batch_levels": levels, "batch_reference": reference,
    }


def fit_technical(expression, design, chunk_size=512, progress_callback=None):
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    n, g = expression.shape
    X = np.column_stack([np.ones(n), design])
    coef = np.empty((X.shape[1], g), np.float32)
    corrected = np.empty_like(expression, dtype=np.float32)
    effect = np.empty_like(expression, dtype=np.float32)
    total_chunks = int(np.ceil(g / chunk_size))
    for chunk_position, start in enumerate(range(0, g, chunk_size), start=1):
        end = min(start + chunk_size, g)
        y = expression[:, start:end].astype(np.float64, copy=False)
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        t = design @ c[1:]
        coef[:, start:end], effect[:, start:end] = c, t
        corrected[:, start:end] = y - t  # preserve gene intercept/mean
        if progress_callback is not None:
            progress_callback(chunk_position, total_chunks)
    return coef, effect, corrected


@guarded_stage("out_dir", "Stage2 Module A")
def run_module_a(rna_expression, gene_names_path, out_dir,
                  log_library_size_path, batch_path=None, keep_mask_path=None,
                  chunk_size=512, resume=False, progress_callback=None, cell_ids_path=None):
    paths = [Path(rna_expression), Path(gene_names_path), Path(log_library_size_path)]
    if batch_path is not None:
        paths.append(Path(batch_path))
    if keep_mask_path is not None:
        paths.append(Path(keep_mask_path))
    if cell_ids_path is not None:
        paths.append(Path(cell_ids_path))
    config = {"chunk_size": int(chunk_size), "model": "depth_and_batch_only_v1"}
    payload = {"inputs": [{"path": str(p.resolve()), "sha256": _hash(p)} for p in paths],
               "config": config}
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    out = Path(out_dir)
    meta_path = out / "module_a_meta.json"
    required = [out / x for x in ("technical_corrected_expression.npy",
                                  "technical_effect.npy", "technical_coefficients.npy",
                                  "gene_names.npy")]
    if cell_ids_path is not None:
        required.append(out / "cell_ids.npy")
    if meta_path.exists() or any(p.exists() for p in required):
        if not resume:
            raise FileExistsError(f"Module A output exists: {out}; use resume or a new directory")
        if not meta_path.exists() or not all(p.exists() for p in required):
            raise RuntimeError("incomplete Module A output; do not resume")
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved.get("fingerprint") != fingerprint:
            raise ValueError("Module A input/config fingerprint changed")
        if any(_hash(p) != saved["outputs"][p.name]["sha256"] for p in required):
            raise ValueError("Module A output content changed")
        return out
    y = np.load(paths[0]).astype(np.float32, copy=False)
    genes = np.load(paths[1], allow_pickle=True).astype(str)
    if y.ndim != 2 or y.shape[1] != len(genes) or not np.isfinite(y).all():
        raise ValueError("invalid expression or gene axis")
    mask = None if keep_mask_path is None else np.load(keep_mask_path)
    if mask is not None and (mask.ndim != 1 or mask.dtype != np.bool_):
        raise ValueError("keep_mask must be a one-dimensional boolean array")
    loglib = _align(np.load(log_library_size_path), len(y), mask, "log_library_size")
    batch = None if batch_path is None else _align(
        np.load(batch_path, allow_pickle=True), len(y), mask, "batch")
    ids = None if cell_ids_path is None else cell_axis(np.load(cell_ids_path, allow_pickle=True), unique=False)
    if ids is not None and len(ids) != len(y):
        raise ValueError("cell ID and expression axes differ")
    design, terms, design_meta = design_matrix(loglib, batch)
    out.mkdir(parents=True, exist_ok=False)
    mark_started(out)
    coef, effect, corrected = fit_technical(
        y, design, chunk_size, progress_callback=progress_callback
    )
    values = {"technical_corrected_expression.npy": corrected,
              "technical_effect.npy": effect, "technical_coefficients.npy": coef,
              "gene_names.npy": genes}
    if ids is not None:
        values["cell_ids.npy"] = ids
    for name, value in values.items():
        np.save(out / name, value)
    meta = {**design_meta, "schema_version": 1, "fingerprint": fingerprint,
            "fingerprint_payload": payload, "model": "depth_and_batch_only",
            "intercept_subtracted": False, "phase_terms": False,
            "subtracted_terms": terms,
            "outputs": {p.name: {"sha256": _hash(p)} for p in required}}
    _atomic_json(meta_path, meta)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rna_expression", type=Path, required=True)
    p.add_argument("--gene_names", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--log_library_size", type=Path, required=True)
    p.add_argument("--batch", type=Path)
    p.add_argument("--keep_mask", type=Path)
    p.add_argument("--chunk_size", type=int, default=512)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cell_ids", type=Path)
    add_progress_arguments(p)
    a = p.parse_args()
    reporter = None

    def progress(completed, total):
        nonlocal reporter
        if reporter is None:
            reporter = build_reporter(a, a.out_dir, device="Device B", step_total=1)
            reporter.start_step(1, "Stage2 Module A technical correction", total=total)
        reporter.update(completed, total=total, message="fitting technical-effect gene chunk")

    run_module_a(
        a.rna_expression, a.gene_names, a.out_dir, a.log_library_size,
        a.batch, a.keep_mask, a.chunk_size, a.resume,
        progress_callback=progress, cell_ids_path=a.cell_ids,
    )
    if reporter is not None:
        reporter.complete_step("technical correction complete")
        reporter.complete("Stage2 Module A completed")
    else:
        print("Module A existing outputs verified")


if __name__ == "__main__":
    main()
