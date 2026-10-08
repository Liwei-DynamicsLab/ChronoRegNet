"""Memory-bounded Stage2 observation preparation.

This is numerically equivalent to ``prepare_observation.prepare`` while
writing expression rows incrementally.  It is intended for formal inputs that
are too large to materialize the log-expression and jitter arrays together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path, block: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(
    pooled_counts: Path,
    out_dir: Path,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
    jitter_sigma: float = 0.1,
    seed: int = 0,
    row_chunk_size: int = 64,
) -> dict[str, object]:
    pooled_counts = Path(pooled_counts)
    out_dir = Path(out_dir)
    if not (0 <= low_pct < high_pct <= 100):
        raise ValueError("require 0 <= low_pct < high_pct <= 100")
    if (not np.isfinite(jitter_sigma) or jitter_sigma < 0
            or type(row_chunk_size) is not int or row_chunk_size < 1):
        raise ValueError("jitter_sigma must be nonnegative and row_chunk_size positive")

    counts = np.load(pooled_counts, mmap_mode="r")
    if (counts.ndim != 2 or 0 in counts.shape or np.iscomplexobj(counts)
            or not np.issubdtype(counts.dtype, np.number)):
        raise ValueError("pooled_counts must be a numeric cells x genes matrix")
    n_rows, n_genes = counts.shape
    library = np.empty(n_rows, dtype=np.float64)
    for start in range(0, n_rows, row_chunk_size):
        stop = min(start + row_chunk_size, n_rows)
        block = np.asarray(counts[start:stop], dtype=np.float64)
        if (not np.isfinite(block).all() or np.any(block < 0)
                or np.any(block > np.finfo(np.float32).max)):
            raise ValueError("pooled_counts contain invalid values")
        library[start:stop] = block.sum(axis=1, dtype=np.float64)
        if stop == n_rows or stop % (32 * row_chunk_size) == 0:
            print(f"LIBRARY_SCAN {stop}/{n_rows}", flush=True)

    lo, hi = np.percentile(library, [low_pct, high_pct])
    keep = (library >= lo) & (library <= hi)
    kept_indices = np.flatnonzero(keep)
    if len(kept_indices) == 0:
        raise ValueError("library filtering removed every profile")

    if not np.isfinite(library).all():
        raise ValueError("pooled library sizes overflowed")
    out_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        "expression": out_dir / "expr_final.npy",
        "log_library_size": out_dir / "log_library_size.npy",
        "keep_mask": out_dir / "keep_mask.npy",
    }
    observed = np.lib.format.open_memmap(
        outputs["expression"], mode="w+", dtype=np.float32,
        shape=(len(kept_indices), n_genes),
    )
    rng = np.random.default_rng(seed)
    for output_start in range(0, len(kept_indices), row_chunk_size):
        rows = kept_indices[output_start:output_start + row_chunk_size]
        log_expr = np.log1p(np.asarray(counts[rows], dtype=np.float32))
        noise = rng.normal(0.0, jitter_sigma, log_expr.shape).astype(np.float32)
        values = log_expr + noise
        if not np.isfinite(values).all():
            raise ValueError("prepared observation is not finite in float32")
        observed[output_start:output_start + len(rows)] = values
        output_stop = output_start + len(rows)
        if output_stop == len(kept_indices) or output_stop % (32 * row_chunk_size) == 0:
            print(f"OBSERVATION_WRITE {output_stop}/{len(kept_indices)}", flush=True)
    observed.flush()
    del observed

    np.save(outputs["log_library_size"], np.log1p(library[keep]).astype(np.float32))
    np.save(outputs["keep_mask"], keep)
    manifest: dict[str, object] = {
        "schema_version": 1,
        "operation": "library_filter -> blockwise log1p -> independent Gaussian jitter (no clipping)",
        "input": {
            "path": str(pooled_counts.resolve()),
            "sha256": sha256_file(pooled_counts),
            "shape": list(counts.shape),
            "dtype": str(counts.dtype),
        },
        "parameters": {
            "low_pct": low_pct,
            "high_pct": high_pct,
            "jitter_sigma": jitter_sigma,
            "seed": seed,
            "row_chunk_size": row_chunk_size,
        },
        "semantics": {
            "jitter_is_training_observation": True,
            "library_size_computed_pre_log1p_pre_jitter": True,
            "jitter_clipped": False,
            "rng_draw_order": "row-major, identical to one-shot Generator.normal",
        },
        "n_input": int(n_rows),
        "n_output": int(keep.sum()),
        "library_cutoffs": [float(lo), float(hi)],
        "outputs": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in outputs.items()
        },
    }
    (out_dir / "observation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled_counts", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--low_pct", type=float, default=0.5)
    parser.add_argument("--high_pct", type=float, default=99.5)
    parser.add_argument("--jitter_sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--row_chunk_size", type=int, default=64)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
