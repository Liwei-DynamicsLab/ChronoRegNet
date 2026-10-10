"""Small deterministic I/O and sparse-matrix helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy.sparse as sp


def sha256_file(path: str | Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def axis_digest(values: Iterable[object]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def file_record(path: str | Path, *, hash_content: bool = True) -> dict[str, Any]:
    item = Path(path).resolve()
    stat = item.stat()
    record: dict[str, Any] = {
        "path": str(item),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if hash_content:
        record["sha256"] = sha256_file(item)
    return record


def atomic_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, destination)


def save_axis(path: str | Path, values: Iterable[object]) -> None:
    Path(path).write_text("\n".join(str(v) for v in values) + "\n", encoding="utf-8")


def csr_payload(prefix: str, matrix: sp.spmatrix) -> dict[str, np.ndarray]:
    csr = matrix.tocsr()
    return {
        f"{prefix}_data": csr.data,
        f"{prefix}_indices": csr.indices,
        f"{prefix}_indptr": csr.indptr,
        f"{prefix}_shape": np.asarray(csr.shape, dtype=np.int64),
    }


def validate_nonnegative(matrix: sp.spmatrix, name: str) -> sp.csr_matrix:
    values = matrix.tocoo(copy=True).data
    if np.iscomplexobj(values) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must contain only finite non-negative evidence")
    with np.errstate(over="ignore", invalid="ignore"):
        csr = matrix.tocsr(copy=True).astype(np.float32, copy=False)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    if csr.nnz and (not np.isfinite(csr.data).all() or np.any(csr.data < 0)):
        raise ValueError(f"{name} must contain only finite non-negative evidence")
    return csr
