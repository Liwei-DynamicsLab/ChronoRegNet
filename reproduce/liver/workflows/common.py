"""Identity checks shared by the selected liver reproduction entry points."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record(path: Path, relative_to: Path | None = None) -> dict:
    path = Path(path)
    return {"path": path.relative_to(relative_to).as_posix() if relative_to else path.name,
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def verify(path: Path, expected: dict) -> dict:
    observed = record(path)
    size = expected.get("bytes", expected.get("size_bytes"))
    if observed["bytes"] != size or observed["sha256"] != expected["sha256"].lower():
        raise ValueError(f"Input identity mismatch: {path.name}")
    return observed


def verify_registry(root: Path, registry: Path) -> list[dict]:
    rows = json.loads(registry.read_text(encoding="utf-8"))
    base = root.resolve()
    out = []
    for item in rows:
        path = (base / item["path"]).resolve()
        if not path.is_relative_to(base):
            raise ValueError("Registry path escapes input root")
        out.append(verify(path, item))
    return out


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_new_output(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing results: {output}")
