"""Run one benchmark command and record reproducible wall-time/CPU/RAM/GPU usage."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from benchmark_core import require_new_directory, sha256_file, write_json


def _resolve_command(command: list[str]) -> list[str]:
    """Run a bare Python child with the profiler's active Conda interpreter."""
    if not command:
        raise ValueError("A command is required after --")
    executable = Path(command[0]).name.lower()
    if executable in {"python", "python.exe"}:
        return [sys.executable, *command[1:]]
    return command


def _query_gpu(query: str) -> subprocess.CompletedProcess[str] | None:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, query, "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result if result.returncode == 0 else None


def _gpu_snapshot() -> list[dict[str, int | str]] | None:
    completed = _query_gpu("--query-gpu=index,name,memory.used,utilization.gpu")
    if completed is None:
        return None
    values: list[dict[str, int | str]] = []
    for line in completed.stdout.splitlines():
        columns = [value.strip() for value in line.split(",")]
        if len(columns) != 4:
            continue
        try:
            values.append(
                {
                    "index": int(columns[0]),
                    "name": columns[1],
                    "memory_used_mib": int(columns[2]),
                    "utilization_percent": int(columns[3]),
                }
            )
        except ValueError:
            continue
    return values


def _process_tree_gpu_sample(process_ids: set[int], tree_observed: bool = True) -> dict[str, object]:
    if not tree_observed:
        return {"memory_mib": None, "status": "UNAVAILABLE_PROCESS_TREE"}
    completed = _query_gpu("--query-compute-apps=pid,used_gpu_memory")
    if completed is None:
        return {"memory_mib": None, "status": "UNAVAILABLE_QUERY"}
    total, matched = 0, False
    for line in completed.stdout.splitlines():
        columns = [value.strip() for value in line.split(",")]
        if len(columns) != 2:
            return {"memory_mib": None, "status": "UNAVAILABLE_MALFORMED_QUERY"}
        try:
            pid = int(columns[0])
        except ValueError:
            return {"memory_mib": None, "status": "UNAVAILABLE_MALFORMED_QUERY"}
        if pid in process_ids:
            matched = True
            try:
                memory = int(columns[1])
            except ValueError:
                return {"memory_mib": None, "status": "UNAVAILABLE_PROCESS_VALUE"}
            if memory < 0:
                return {"memory_mib": None, "status": "UNAVAILABLE_PROCESS_VALUE"}
            total += memory
    return {"memory_mib": total if matched else None,
            "status": "RECORDED" if matched else "NO_MATCHING_PROCESS_OBSERVED"}


def _process_tree_gpu_memory_mib(process_ids: set[int]) -> int | None:
    return _process_tree_gpu_sample(process_ids)["memory_mib"]


def _gpu_peaks(samples: list[dict[str, object]]) -> tuple[int | None, int | None]:
    """Summarize process-attributable memory and device-wide utilization."""
    memory_values: list[int] = []
    utilization_values: list[int] = []
    for sample in samples:
        process_memory = sample.get("process_tree_gpu_memory_mib")
        if isinstance(process_memory, int):
            memory_values.append(process_memory)
        gpus = sample.get("gpus")
        if not isinstance(gpus, list):
            continue
        for gpu in gpus:
            if not isinstance(gpu, dict):
                continue
            utilization = gpu.get("utilization_percent")
            if isinstance(utilization, int):
                utilization_values.append(utilization)
    return (
        max(memory_values) if memory_values else None,
        max(utilization_values) if utilization_values else None,
    )


def profile(
    command: list[str],
    output: Path,
    interval_s: float = 1.0,
    measure_gpu: bool = True,
) -> Path:
    requested_command = list(command)
    command = _resolve_command(command)
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("interval_s must be finite and positive")
    output = require_new_directory(output)
    stdout_path = output / "child_stdout.log"
    stderr_path = output / "child_stderr.log"
    started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    started = time.monotonic()
    with stdout_path.open("w", encoding="utf-8", newline="") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8", newline=""
    ) as stderr_handle:
        process = subprocess.Popen(command, stdout=stdout_handle, stderr=stderr_handle)
        psutil_imported = False
        process_handle = None
        try:
            import psutil  # type: ignore

            psutil_imported = True
            try:
                process_handle = psutil.Process(process.pid)
            except psutil.Error:  # type: ignore[union-attr]
                process_handle = None
        except ImportError:
            psutil = None  # type: ignore

        peak_rss = 0
        peak_cpu_percent = 0.0
        cpu_ram_sampled = False
        cpu_sampled = False
        process_cache = {}
        gpu_samples: list[dict[str, object]] = []
        while process.poll() is None:
            process_ids = {process.pid}
            tree_observed = False
            if process_handle is not None:
                try:
                    descendants = [process_handle, *process_handle.children(recursive=True)]
                    tree_observed = True
                except psutil.Error:  # type: ignore[union-attr]
                    process_handle = None
                    descendants = []
                rss = 0
                cpu_percent = 0.0
                cpu_measured = False
                for child in descendants:
                    try:
                        process_ids.add(child.pid)
                        identity = (child.pid, child.create_time())
                        previous = process_cache.get(identity)
                        if previous is not None:
                            child = previous
                        memory = child.memory_info().rss
                        measured_cpu = child.cpu_percent(interval=None)
                        if previous is not None:
                            cpu_percent += measured_cpu
                            cpu_measured = True
                        process_cache[identity] = child
                        rss += memory
                        cpu_ram_sampled = True
                    except psutil.Error:  # type: ignore[union-attr]
                        continue
                peak_rss = max(peak_rss, rss)
                if cpu_measured:
                    peak_cpu_percent = max(peak_cpu_percent, cpu_percent)
                    cpu_sampled = True
            if measure_gpu:
                gpu = _gpu_snapshot()
                process_gpu = _process_tree_gpu_sample(process_ids, tree_observed)
                if gpu is not None or process_gpu["status"] != "UNAVAILABLE_QUERY":
                    gpu_samples.append(
                        {
                            "elapsed_s": time.monotonic() - started,
                            "gpus": gpu or [],
                            "process_tree_gpu_memory_mib": process_gpu["memory_mib"],
                            "process_tree_gpu_status": process_gpu["status"],
                        }
                    )
            time.sleep(interval_s)
        return_code = process.wait()
    peak_process_tree_gpu_memory_mib, peak_device_gpu_utilization_percent = _gpu_peaks(
        gpu_samples
    )
    write_json(
        output / "resource_profile.json",
        {
            "technical_status": "PASS" if return_code == 0 else "FAIL",
            "command": command,
            "requested_command": requested_command,
            "child_logs": {
                "stdout": {"path": stdout_path.name, "sha256": sha256_file(stdout_path)},
                "stderr": {"path": stderr_path.name, "sha256": sha256_file(stderr_path)},
            },
            "started_utc": started_utc,
            "wall_time_seconds": time.monotonic() - started,
            "return_code": return_code,
            "sampling_interval_seconds": interval_s,
            "cpu_ram_status": (
                "RECORDED"
                if cpu_ram_sampled
                else "UNAVAILABLE_process_exited_before_first_sample"
                if psutil_imported
                else "UNAVAILABLE_psutil_missing"
            ),
            "peak_process_tree_rss_bytes": peak_rss if cpu_ram_sampled else None,
            "peak_process_tree_cpu_percent": peak_cpu_percent if cpu_sampled else None,
            "cpu_status": "RECORDED" if cpu_sampled else "UNAVAILABLE_NO_SECOND_SAMPLE",
            "cpu_sampling_scope": "sampled_process_tree_persistent_handles_v2",
            "peak_process_tree_gpu_memory_mib": peak_process_tree_gpu_memory_mib,
            "gpu_sampling_status": "ENABLED" if measure_gpu else "DISABLED_CPU_ONLY",
            "gpu_memory_scope": "sampled_process_tree_only_v2" if measure_gpu else "not_applicable_cpu_only",
            "gpu_memory_status": (
                "RECORDED_SAMPLED_MAX"
                if peak_process_tree_gpu_memory_mib is not None
                else "UNAVAILABLE"
                if measure_gpu
                else "NOT_APPLICABLE_CPU_ONLY"
            ),
            "gpu_measured_samples": sum(s["process_tree_gpu_memory_mib"] is not None for s in gpu_samples),
            "measurement_limits": "Sampled maxima may miss transient peaks. Wall time includes command launch, polling and profiling overhead. Device-wide memory never substitutes for process memory.",
            "peak_device_gpu_utilization_percent": peak_device_gpu_utilization_percent,
            "gpu_samples": gpu_samples,
        },
    )
    if return_code != 0:
        raise SystemExit(return_code)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    profile(command, args.output, args.interval, measure_gpu=not args.no_gpu)


if __name__ == "__main__":
    main()
