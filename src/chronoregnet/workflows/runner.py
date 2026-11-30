"""Run a recorded sequence of ChronoRegNet commands from a JSON configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from ..cli import COMMANDS


def load_workflow(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"output_dir", "steps"}:
        raise ValueError("Workflow must contain output_dir and steps")
    if not isinstance(config["output_dir"], str) or not config["output_dir"].strip():
        raise ValueError("output_dir must be a nonempty path")
    if not isinstance(config["steps"], list) or not config["steps"]:
        raise ValueError("steps must be a nonempty list")
    names = set()
    for step in config["steps"]:
        if not isinstance(step, dict) or set(step) != {"name", "command", "expected_outputs"}:
            raise ValueError("Each step requires name, command, and expected_outputs")
        name = step["name"]
        if not isinstance(name, str) or not name.replace("_", "").replace("-", "").isalnum() or name in names:
            raise ValueError("Step names must be unique letters, digits, hyphens or underscores")
        names.add(name)
        command = step["command"]
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError("Step command must be a list of command-line arguments")
        if not any(tuple(command[:len(key)]) == key for key in COMMANDS if key != ("run",)):
            raise ValueError(f"Unsupported workflow command: {command}")
        outputs = step["expected_outputs"]
        if not isinstance(outputs, list) or not outputs or not all(isinstance(p, str) and p.strip() for p in outputs):
            raise ValueError("Each step must identify its expected output files")
    return config


def run(path: Path, check_only: bool = False) -> int:
    path = path.resolve()
    config = load_workflow(path)
    if check_only:
        print(f"Workflow configuration valid: {len(config['steps'])} steps; no commands executed")
        return 0
    output = (path.parent / config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    record = {"schema_version": 1, "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "status": "RUNNING", "steps": []}
    manifest = output / "workflow_manifest.json"

    def save():
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(manifest)

    save()
    try:
        for step in config["steps"]:
            item = {"name": step["name"], "command": step["command"], "status": "RUNNING"}
            record["steps"].append(item)
            save()
            for expected in step["expected_outputs"]:
                if (path.parent / expected).exists():
                    raise FileExistsError(f"Step {step['name']} output already exists: {expected}")
            start = time.monotonic()
            with (output / f"{step['name']}.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run([sys.executable, "-m", "chronoregnet", *step["command"]],
                                           cwd=path.parent, stdout=log, stderr=subprocess.STDOUT, check=False)
            item["seconds"] = time.monotonic() - start
            item["returncode"] = completed.returncode
            if completed.returncode:
                raise RuntimeError(f"Workflow step {step['name']} failed with code {completed.returncode}")
            files = []
            for expected in step["expected_outputs"]:
                file = path.parent / expected
                if not file.is_file():
                    raise FileNotFoundError(f"Step {step['name']} did not produce {expected}")
                digest = hashlib.sha256()
                with file.open("rb") as handle:
                    for block in iter(lambda: handle.read(8 << 20), b""):
                        digest.update(block)
                files.append({"path": expected, "bytes": file.stat().st_size, "sha256": digest.hexdigest()})
            item.update(status="COMPLETED", outputs=files)
            save()
        record["status"] = "COMPLETED"
    except BaseException as exc:
        record["status"] = "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
        if record["steps"]:
            record["steps"][-1]["status"] = record["status"]
        record["error"] = str(exc)
        raise
    finally:
        save()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    return run(args.config, args.check_only)
