"""Align metadata and exact pre-jitter sequencing depth with observations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chronoregnet.circagrn.input_identity import pooled_digest


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(8 << 20), b""):
            h.update(x)
    return h.hexdigest()


def prepare(pooled_counts: Path, metadata_csv: Path, keep_mask: Path,
            out_dir: Path, cell_type_col: str = "cell_type",
            batch_col: str = "batch", condition_col: str = "group",
            row_chunk_size: int = 256) -> dict:
    paths = [Path(pooled_counts), Path(metadata_csv), Path(keep_mask)]
    pooled_counts, metadata_csv, keep_mask = paths
    out_dir = Path(out_dir)
    if type(row_chunk_size) is not int or row_chunk_size < 1:
        raise ValueError("row_chunk_size must be positive")
    counts = np.load(pooled_counts, mmap_mode="r")
    mask = np.load(keep_mask)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError("keep_mask must be a one-dimensional boolean array")
    table = pd.read_csv(metadata_csv)
    if counts.ndim != 2 or len(counts) != len(mask) or len(table) != len(mask):
        raise ValueError("pooled counts, keep mask, and metadata rows do not align")
    count_hash = pooled_digest(pooled_counts, counts.shape)
    mask_hash = _hash(keep_mask)
    observation = keep_mask.with_name("observation_manifest.json")
    if observation.is_file():
        record = json.loads(observation.read_text(encoding="utf-8-sig"))
        if record.get("input", {}).get("sha256", "").lower() != count_hash:
            raise ValueError("Pooled RNA differs from the observation input")
        if record.get("outputs", {}).get("keep_mask", {}).get("sha256", "").lower() != mask_hash:
            raise ValueError("Keep mask differs from the observation output")
    elif counts.shape[0] == counts.shape[1]:
        raise ValueError("Square pooled RNA requires observation_manifest.json beside the keep mask")
    mapping = {"cell_type": cell_type_col, "batch": batch_col,
               "condition": condition_col}
    missing = [v for v in mapping.values() if v not in table.columns]
    if missing:
        raise ValueError(f"metadata columns missing: {missing}")
    idx = np.flatnonzero(mask)
    loglib = np.empty(len(idx), np.float32)
    for start in range(0, len(idx), row_chunk_size):
        rows = idx[start:start + row_chunk_size]
        block = np.asarray(counts[rows])
        if np.iscomplexobj(block) or not np.isfinite(block).all() or np.any(block < 0):
            raise ValueError("invalid pooled counts")
        sums = block.astype(np.float64).sum(axis=1)
        if not np.isfinite(sums).all() or np.any(sums < 0):
            raise ValueError("invalid pooled counts")
        loglib[start:start + len(rows)] = np.log1p(sums)
    if any(table.loc[mask, column].isna().any() for column in mapping.values()):
        raise ValueError("missing values in selected metadata")
    names = ["log_library_size.npy", "cell_type.npy", "batch.npy", "condition.npy", "metadata_manifest.json"]
    if any((out_dir / name).exists() for name in names):
        raise FileExistsError("metadata output files already exist; use a new directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"log_library_size": out_dir / "log_library_size.npy"}
    np.save(outputs["log_library_size"], loglib)
    for name, column in mapping.items():
        values = table.loc[mask, column].to_numpy()
        if pd.isna(values).any():
            raise ValueError(f"missing values in {column}")
        outputs[name] = out_dir / f"{name}.npy"
        np.save(outputs[name], values)
    manifest = {
        "schema_version": 1, "n_raw": len(mask), "n_kept": int(mask.sum()),
        "columns": mapping, "library_size_pre_log1p_pre_jitter": True,
        "inputs": {p.name: {"path": str(p.resolve()), "sha256": digest}
                   for p, digest in zip(paths, (count_hash, _hash(metadata_csv), mask_hash))},
        "outputs": {k: {"path": str(v.resolve()), "sha256": _hash(v)} for k, v in outputs.items()},
    }
    (out_dir / "metadata_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pooled_counts", type=Path, required=True)
    p.add_argument("--metadata_csv", type=Path, required=True)
    p.add_argument("--keep_mask", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--cell_type_col", default="cell_type")
    p.add_argument("--batch_col", default="batch")
    p.add_argument("--condition_col", default="group")
    p.add_argument("--row_chunk_size", type=int, default=256)
    print(json.dumps(prepare(**vars(p.parse_args(argv))), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
