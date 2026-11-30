"""File identity helpers for phase-dispersion reproduction."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def record(path):
    path=Path(path)
    md5, sha=hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            md5.update(block); sha.update(block)
    return {"file":path.name,"bytes":path.stat().st_size,"md5":md5.hexdigest(),"sha256":sha.hexdigest()}

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
