from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


class ProfileError(RuntimeError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_nvidia_smi_process_memory(output: str, *, process_ids: set[int]) -> int | None:
    total, matched = 0, False
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [value.strip() for value in line.split(',')]
        if len(fields) != 2:
            return None
        try:
            pid = int(fields[0])
        except ValueError:
            return None
        if pid not in process_ids:
            continue
        try:
            memory = int(fields[1])
        except ValueError:
            return None
        if memory < 0:
            return None
        total += memory
        matched = True
    return total if matched else None


def _sample_gpu_memory_mib(process_ids: set[int]) -> tuple[str, int | None]:
    if not process_ids:
        return 'no_profiled_process', None
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 'unavailable', None
    if result.returncode != 0:
        return 'unavailable', None
    memory = parse_nvidia_smi_process_memory(result.stdout, process_ids=process_ids)
    return ('available', memory) if memory is not None else ('unattributed', None)


def _process_tree(root: Any, psutil_module: Any, cache: dict) -> list[tuple[Any, bool]]:
    try:
        discovered = [root, *root.children(recursive=True)]
    except (psutil_module.Error, OSError):
        discovered = [root]
    current = {}
    for process in discovered:
        try:
            key = (process.pid, process.create_time())
            if key in current:
                continue
            known = key in cache
            handle = cache[key] if known else process
            if not known:
                handle.cpu_percent(interval=None)
            current[key] = (handle, known)
        except (psutil_module.Error, OSError):
            continue
    cache.clear()
    cache.update({key: pair[0] for key, pair in current.items()})
    return list(current.values())


def run_profiled_command(
    *, command: Iterable[str], resource_output: Path, sample_interval_seconds: float,
) -> dict[str, Any]:
    command_values = [str(value) for value in command]
    if not command_values:
        raise ProfileError('command must not be empty')
    if not math.isfinite(sample_interval_seconds) or sample_interval_seconds <= 0:
        raise ProfileError('sample interval must be finite and positive')
    if resource_output.exists() or not resource_output.parent.is_dir():
        raise ProfileError(f'resource output must be new and its parent must exist: {resource_output}')
    import psutil

    lock_path = resource_output.with_name(resource_output.name + '.lock')
    with lock_path.open('x', encoding='utf-8') as lock:
        lock.write(_utc_now() + '\n')
    try:
        if resource_output.exists():
            raise ProfileError(f'refusing to overwrite resource profile: {resource_output}')
        return _run(command_values, resource_output, sample_interval_seconds, psutil)
    finally:
        lock_path.unlink()


def _run(command: list[str], output: Path, interval: float, psutil: Any) -> dict[str, Any]:
    started_at, started = _utc_now(), time.monotonic()
    child = subprocess.Popen(command)
    finished = threading.Event()
    exit_record = {}

    def wait_for_exit():
        exit_record['code'] = child.wait()
        exit_record['elapsed'] = time.monotonic() - started
        exit_record['utc'] = _utc_now()
        finished.set()

    waiter = threading.Thread(target=wait_for_exit, daemon=True)
    waiter.start()
    try:
        root = psutil.Process(child.pid)
    except (psutil.Error, OSError):
        root = None
    cache, observed = {}, {child.pid}
    cpu_values, rss_values, gpu_values = [], [], []
    sample_count = 0
    gpu_status = 'not_sampled'
    if root is not None:
        _process_tree(root, psutil, cache)
    while not finished.wait(interval):
        processes = _process_tree(root, psutil, cache) if root is not None else []
        pids, cpu_sample, rss_sample = set(), [], []
        for process, known in processes:
            try:
                rss_sample.append(int(process.memory_info().rss))
                pids.add(process.pid)
                if known:
                    cpu_sample.append(float(process.cpu_percent(interval=None)))
            except (psutil.Error, OSError):
                continue
        observed.update(pids)
        if cpu_sample:
            cpu_values.append(sum(cpu_sample))
        if rss_sample:
            rss_values.append(sum(rss_sample))
        status, memory = _sample_gpu_memory_mib(pids)
        if memory is not None:
            gpu_values.append(memory)
            gpu_status = 'available'
        elif gpu_status != 'available':
            gpu_status = status
        sample_count += 1
    waiter.join()
    payload = {
        'schema_version': '1.1', 'artifact': 'benchmark_resource_profile',
        'started_at_utc': started_at, 'completed_at_utc': exit_record['utc'],
        'command': command, 'target_exit_code': exit_record['code'],
        'wall_time_seconds': exit_record['elapsed'],
        'wall_time_boundary': 'Popen invocation to child.wait completion; excludes later sampler delay',
        'profiler_elapsed_seconds': time.monotonic() - started,
        'sample_interval_seconds': interval, 'sample_count': sample_count,
        'observed_process_ids': sorted(observed),
        'cpu': {
            'unit': 'percent of one logical CPU; process-tree sum may exceed 100',
            'mean_process_tree_percent': sum(cpu_values) / len(cpu_values) if cpu_values else None,
            'peak_process_tree_percent': max(cpu_values, default=None),
            'valid_samples': len(cpu_values),
        },
        'memory': {'peak_process_tree_rss_bytes': max(rss_values, default=None), 'valid_samples': len(rss_values)},
        'gpu': {
            'sampling_status': gpu_status, 'peak_process_tree_memory_mib': max(gpu_values, default=None),
            'valid_samples': len(gpu_values),
            'interpretation': 'Missing or unattributed process memory is unknown, not zero.',
        },
        'measurement_limitations': 'Sampled peaks can miss short-lived processes and between-sample maxima. The target must wait for its workers.',
    }
    with output.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return payload


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description='Profile one benchmark process tree.')
    result.add_argument('--resource-output', type=Path, required=True)
    result.add_argument('--sample-interval-seconds', type=float, default=1.0)
    result.add_argument('command', nargs=argparse.REMAINDER)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    try:
        result = run_profiled_command(command=command, resource_output=args.resource_output,
                                      sample_interval_seconds=args.sample_interval_seconds)
    except (ImportError, OSError, ProfileError, ValueError) as error:
        print(f'TECHNICAL FAIL: {error}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result['target_exit_code'])


if __name__ == '__main__':
    raise SystemExit(main())
