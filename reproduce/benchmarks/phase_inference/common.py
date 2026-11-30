from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

COHORTS = ("n_00060", "n_00600", "n_06000", "n_10000")


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def record(path):
    path = Path(path)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            md5.update(block)
            sha.update(block)
    return {"path": str(path), "bytes": path.stat().st_size,
            "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def verify_record(path, expected):
    observed = record(path)
    for field in ("bytes", "md5", "sha256"):
        if field in expected and observed[field] != expected[field]:
            raise ValueError(f"File identity differs: {path}: {field}")
    return observed
