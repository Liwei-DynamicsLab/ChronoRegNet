"""Canonical Stage2 observation preparation: filter, log1p, then unclipped Gaussian jitter.

Device B PowerShell historical transcript (not executable; never jitter twice):
The PUBLIC_PATH_INDEX IDs below identify registered Device B historical paths.
This transcript cannot run: the input resources lack a public acquisition route.
Use verified local inputs and the parameterized CLI for any new Device B run.
python -u "public-path-index:P0196" `
  --pooled_counts "public-path-index:P0197" `
  --out_dir "public-path-index:P0198" `
  --low_pct 0.5 `
  --high_pct 99.5 `
  --jitter_sigma 0.1 `
  --seed 2026
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path, block: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(pooled_counts: Path, out_dir: Path, low_pct: float = .5,
            high_pct: float = 99.5, jitter_sigma: float = .1,
            seed: int = 0) -> dict:
    pooled_counts, out_dir = Path(pooled_counts), Path(out_dir)
    if not (0 <= low_pct < high_pct <= 100) or not np.isfinite(jitter_sigma) or jitter_sigma < 0:
        raise ValueError("require 0 <= low_pct < high_pct <= 100 and jitter_sigma >= 0")
    counts = np.load(pooled_counts, mmap_mode="r")
    if (counts.ndim != 2 or 0 in counts.shape or np.iscomplexobj(counts)
            or not np.issubdtype(counts.dtype, np.number)):
        raise ValueError("pooled_counts must be a numeric cells x genes matrix")
    for start in range(0, len(counts), 256):
        block = counts[start:start + 256]
        if not np.isfinite(block).all() or np.any(block < 0):
            raise ValueError("pooled_counts contain invalid values")
    library = np.asarray(counts.sum(axis=1, dtype=np.float64)).reshape(-1)
    if not np.isfinite(library).all() or np.any(library < 0):
        raise ValueError("pooled_counts contain invalid values")
    lo, hi = np.percentile(library, [low_pct, high_pct])
    keep = (library >= lo) & (library <= hi)
    log_expr = np.log1p(np.asarray(counts[keep], dtype=np.float32))
    noise = np.random.default_rng(seed).normal(0.0, jitter_sigma, log_expr.shape).astype(np.float32)
    observed = (log_expr + noise).astype(np.float32)  # intentionally not clipped
    if not np.isfinite(observed).all():
        raise ValueError("prepared observation is not finite in float32")
    log_library = np.log1p(library[keep]).astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        "expression": out_dir / "expr_final.npy",
        "log_library_size": out_dir / "log_library_size.npy",
        "keep_mask": out_dir / "keep_mask.npy",
    }
    np.save(outputs["expression"], observed)
    np.save(outputs["log_library_size"], log_library)
    np.save(outputs["keep_mask"], keep)
    manifest = {
        "schema_version": 1,
        "operation": "library_filter -> log1p -> independent Gaussian jitter (no clipping)",
        "input": {"path": str(pooled_counts.resolve()), "sha256": sha256_file(pooled_counts),
                  "shape": list(counts.shape), "dtype": str(counts.dtype)},
        "parameters": {"low_pct": low_pct, "high_pct": high_pct,
                       "jitter_sigma": jitter_sigma, "seed": seed},
        "semantics": {"jitter_is_training_observation": True,
                      "library_size_computed_pre_log1p_pre_jitter": True,
                      "jitter_clipped": False},
        "n_input": int(len(library)), "n_output": int(keep.sum()),
        "library_cutoffs": [float(lo), float(hi)],
        "outputs": {k: {"path": str(v.resolve()), "sha256": sha256_file(v)}
                    for k, v in outputs.items()},
    }
    (out_dir / "observation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pooled_counts", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--low_pct", type=float, default=.5)
    p.add_argument("--high_pct", type=float, default=99.5)
    p.add_argument("--jitter_sigma", type=float, default=.1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print(json.dumps(prepare(**vars(a)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
