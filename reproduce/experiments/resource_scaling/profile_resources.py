"""Profile one benchmark command with failure-safe CPU, RAM, and GPU records.

This profiler is intentionally independent of benchmark scoring.  It writes an
append-only sample CSV while the child is alive and always attempts to write a
summary JSON when the child exits.  GPU evidence contains both PID-attributed
memory (when NVIDIA exposes it) and an exclusive-device delta from the
pre-launch baseline.  The two quantities are never silently interchanged.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
SAMPLE_FIELDS = ('observed_at_utc', 'elapsed_seconds', 'process_count', 'process_tree_cpu_percent', 'process_tree_rss_bytes', 'gpu_device_used_mib', 'gpu_device_delta_mib', 'gpu_process_tree_mib', 'gpu_query_status')

class ProfileError(RuntimeError):
    pass

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    temporary.replace(path)

def parse_gpu_device_used(output: str) -> int | None:
    values: list[int] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        value = line.strip().split(',', maxsplit=1)[0].strip()
        try:
            memory = int(value)
        except ValueError:
            return None
        if memory < 0:
            return None
        values.append(memory)
    return sum(values) if values else None

def parse_compute_processes(output: str, process_ids: set[int]) -> tuple[str, int | None]:
    """Parse NVIDIA process memory without treating WDDM N/A as zero."""
    matched_numeric: list[int] = []
    matched_na = False
    query_contains_na = False
    for line in output.splitlines():
        fields = [value.strip() for value in line.split(',')]
        if len(fields) < 2:
            continue
        try:
            process_id = int(fields[0])
        except ValueError:
            continue
        raw_memory = fields[-1]
        if raw_memory.upper() in {'N/A', '[N/A]', 'NOT SUPPORTED', '[NOT SUPPORTED]'}:
            query_contains_na = True
            if process_id in process_ids:
                matched_na = True
            continue
        try:
            memory = int(raw_memory)
        except ValueError:
            query_contains_na = True
            matched_na |= process_id in process_ids
            continue
        if memory < 0:
            query_contains_na = True
            matched_na |= process_id in process_ids
            continue
        if process_id in process_ids:
            matched_numeric.append(memory)
    if matched_numeric and matched_na:
        return ('PID_PARTIAL_MEMORY_NA', None)
    if matched_numeric:
        return ('PID_NUMERIC', sum(matched_numeric))
    if matched_na:
        return ('PID_MATCH_MEMORY_NA', None)
    if query_contains_na:
        return ('NO_PID_MATCH_QUERY_HAS_NA', None)
    return ('NO_PID_MATCH_NUMERIC_QUERY', 0)

def nvidia_snapshot(process_ids: set[int]) -> dict[str, Any]:
    executable = shutil.which('nvidia-smi')
    if executable is None:
        return {'device_used_mib': None, 'process_tree_mib': None, 'query_status': 'NVIDIA_SMI_MISSING'}
    try:
        device = subprocess.run([executable, '--query-gpu=memory.used', '--format=csv,noheader,nounits'], check=False, capture_output=True, text=True, timeout=10)
        processes = subprocess.run([executable, '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {'device_used_mib': None, 'process_tree_mib': None, 'query_status': 'NVIDIA_QUERY_EXCEPTION'}
    device_used = parse_gpu_device_used(device.stdout) if device.returncode == 0 else None
    if processes.returncode != 0:
        return {'device_used_mib': device_used, 'process_tree_mib': None, 'query_status': 'PROCESS_QUERY_FAILED'}
    status, process_memory = parse_compute_processes(processes.stdout, process_ids)
    return {'device_used_mib': device_used, 'process_tree_mib': process_memory, 'query_status': status}

def classify_failure(exit_code: int, logs: Iterable[Path]) -> str | None:
    if exit_code == 0:
        return None
    fragments: list[str] = []
    for path in logs:
        if not path.is_file():
            continue
        try:
            fragments.append(path.read_text(encoding='utf-8', errors='replace')[-200000:])
        except OSError:
            continue
    text = '\n'.join(fragments).lower()
    if 'cuda out of memory' in text or 'torch.cuda.outofmemoryerror' in text:
        return 'CUDA_OUT_OF_MEMORY'
    if 'memoryerror' in text or 'cannot allocate memory' in text:
        return 'HOST_OUT_OF_MEMORY'
    if exit_code in {-1073741819, 3221225477}:
        return 'ACCESS_VIOLATION_OR_NATIVE_CRASH'
    if exit_code in {-1073741502, 3221225794}:
        return 'STATUS_DLL_INIT_FAILED'
    return 'NONZERO_EXIT'

def _live_tree(root: Any, tracked: dict[int, Any], psutil_module: Any) -> list[Any]:
    try:
        candidates = [root, *root.children(recursive=True)] if root is not None else []
    except (psutil_module.Error, OSError):
        candidates = []
    for process in candidates:
        try:
            previous = tracked.get(process.pid)
            if previous is None or previous.create_time() != process.create_time():
                tracked[process.pid] = process
        except (psutil_module.Error, OSError):
            continue
    live: list[Any] = []
    for process_id, process in list(tracked.items()):
        try:
            if process.is_running():
                live.append(process)
            else:
                tracked.pop(process_id, None)
        except (psutil_module.Error, OSError):
            tracked.pop(process_id, None)
    return live

def _terminate_process_tree(child: Any, root: Any, tracked: dict[int, Any], psutil_module: Any) -> None:
    processes = _live_tree(root, tracked, psutil_module)
    children = [process for process in processes if process.pid != child.pid]
    for process in reversed(children):
        try:
            process.terminate()
        except (psutil_module.Error, OSError):
            continue
    try:
        child.terminate()
    except OSError:
        pass
    _, alive = psutil_module.wait_procs(children, timeout=5)
    for process in alive:
        try:
            process.kill()
        except (psutil_module.Error, OSError):
            continue
    try:
        child.wait(timeout=5)
    except (OSError, subprocess.SubprocessError):
        try:
            child.kill()
            child.wait(timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass

def run_profiled_command(*, command: Iterable[str], output: Path, sample_interval_seconds: float=1.0, exclusive_gpu: bool=False, tee_output: bool=False) -> dict[str, Any]:
    command_values = [str(value) for value in command]
    if not command_values:
        raise ProfileError('command must not be empty')
    if not math.isfinite(sample_interval_seconds) or sample_interval_seconds <= 0:
        raise ProfileError('sample interval must be positive')
    if output.exists():
        raise ProfileError(f'refusing to overwrite profiler output: {output}')
    output.mkdir(parents=True)
    stdout_path = output / 'child_stdout.log'
    stderr_path = output / 'child_stderr.log'
    samples_path = output / 'resource_samples.csv'
    summary_path = output / 'resource_profile.json'
    command_path = output / 'command.json'
    write_json(command_path, {'schema_version': '1.0', 'created_at_utc': utc_now(), 'command': command_values, 'cwd': os.getcwd(), 'exclusive_gpu': exclusive_gpu})
    try:
        import psutil
    except ImportError as error:
        raise ProfileError('psutil is required') from error
    baseline = nvidia_snapshot(set())
    baseline_device = baseline['device_used_mib']
    started_at = utc_now()
    started = time.monotonic()
    peak_rss = 0
    cpu_values: list[float] = []
    process_gpu_values: list[int] = []
    device_delta_values: list[int] = []
    gpu_statuses: set[str] = set()
    observed_pids: set[int] = set()
    sample_count = 0
    process_sample_count = 0
    profiler_error = None
    return_code = -1
    with stdout_path.open('w', encoding='utf-8', newline='\n') as stdout_handle, stderr_path.open('w', encoding='utf-8', newline='\n') as stderr_handle, samples_path.open('x', encoding='utf-8', newline='') as sample_handle:
        writer = csv.DictWriter(sample_handle, fieldnames=SAMPLE_FIELDS, lineterminator='\n')
        writer.writeheader()
        child = subprocess.Popen(command_values, stdout=subprocess.PIPE if tee_output else stdout_handle, stderr=subprocess.PIPE if tee_output else stderr_handle, text=tee_output, bufsize=1 if tee_output else -1)
        pumps: list[threading.Thread] = []
        if tee_output:

            def pump(stream: Any, handle: Any, console: Any) -> None:
                if stream is None:
                    return
                for line in stream:
                    handle.write(line)
                    handle.flush()
                    console.write(line)
                    console.flush()
            pumps = [threading.Thread(target=pump, args=(child.stdout, stdout_handle, sys.stdout), daemon=True), threading.Thread(target=pump, args=(child.stderr, stderr_handle, sys.stderr), daemon=True)]
            for thread in pumps:
                thread.start()
        try:
            root = psutil.Process(child.pid)
        except psutil.NoSuchProcess:
            root = None
        tracked: dict[int, Any] = {} if root is None else {child.pid: root}
        interrupted = False
        try:
            while True:
                processes = _live_tree(root, tracked, psutil)
                process_ids: set[int] = set()
                rss = 0
                cpu = 0.0
                for process in processes:
                    try:
                        rss += int(process.memory_info().rss)
                        cpu += float(process.cpu_percent(interval=None))
                        process_ids.add(process.pid)
                    except (psutil.Error, OSError):
                        continue
                observed_pids.update(process_ids)
                if process_ids:
                    process_sample_count += 1
                    peak_rss = max(peak_rss, rss)
                    cpu_values.append(cpu)
                gpu = nvidia_snapshot(process_ids)
                device_used = gpu['device_used_mib']
                device_delta = max(0, int(device_used) - int(baseline_device)) if device_used is not None and baseline_device is not None else None
                process_gpu = gpu['process_tree_mib']
                if isinstance(process_gpu, int):
                    process_gpu_values.append(process_gpu)
                if isinstance(device_delta, int):
                    device_delta_values.append(device_delta)
                gpu_statuses.add(str(gpu['query_status']))
                writer.writerow({'observed_at_utc': utc_now(), 'elapsed_seconds': f'{time.monotonic() - started:.6f}', 'process_count': len(process_ids), 'process_tree_cpu_percent': f'{cpu:.6f}', 'process_tree_rss_bytes': rss, 'gpu_device_used_mib': '' if device_used is None else device_used, 'gpu_device_delta_mib': '' if device_delta is None else device_delta, 'gpu_process_tree_mib': '' if process_gpu is None else process_gpu, 'gpu_query_status': gpu['query_status']})
                sample_handle.flush()
                sample_count += 1
                if child.poll() is not None:
                    break
                time.sleep(sample_interval_seconds)
            return_code = child.wait()
            for thread in pumps:
                thread.join(timeout=5.0)
        except KeyboardInterrupt:
            interrupted = True
            _terminate_process_tree(child, root, tracked, psutil)
            return_code = 130
        except Exception as error:
            _terminate_process_tree(child, root, tracked, psutil)
            return_code = 1
            profiler_error = f'{type(error).__name__}: {error}'
    process_peak = max(process_gpu_values) if process_gpu_values else None
    delta_peak = max(device_delta_values) if device_delta_values else None
    complete_pid_samples = gpu_statuses <= {'PID_NUMERIC', 'NO_PID_MATCH_NUMERIC_QUERY'}
    if complete_pid_samples and process_peak is not None and any((value > 0 for value in process_gpu_values)):
        formal_gpu = process_peak
        formal_gpu_basis = 'PID_ATTRIBUTED_NVIDIA_SMI'
    elif exclusive_gpu and delta_peak is not None:
        formal_gpu = delta_peak
        formal_gpu_basis = 'EXCLUSIVE_DEVICE_DELTA_FALLBACK'
    elif complete_pid_samples and process_peak == 0 and (not exclusive_gpu):
        formal_gpu = 0
        formal_gpu_basis = 'PID_QUERY_RECORDED_ZERO'
    else:
        formal_gpu = None
        formal_gpu_basis = 'UNAVAILABLE'
    payload: dict[str, Any] = {'schema_version': '1.0', 'artifact': 'benchmark_resource_profile_v2', 'technical_status': 'INTERRUPTED' if interrupted else 'PASS' if return_code == 0 else 'FAIL', 'started_at_utc': started_at, 'completed_at_utc': utc_now(), 'wall_time_seconds': time.monotonic() - started, 'target_exit_code': return_code, 'failure_class': 'USER_INTERRUPT' if interrupted else classify_failure(return_code, (stdout_path, stderr_path)), 'sample_interval_seconds': sample_interval_seconds, 'sample_count': sample_count, 'observed_process_ids': sorted(observed_pids), 'cpu': {'unit': 'percent of one logical CPU; process-tree sum may exceed 100', 'mean_process_tree_percent': sum(cpu_values) / len(cpu_values) if cpu_values else None, 'peak_process_tree_percent': max(cpu_values) if cpu_values else None}, 'memory': {'peak_process_tree_rss_bytes': peak_rss if sample_count else None}, 'gpu': {'baseline_device_used_mib': baseline_device, 'peak_process_tree_memory_mib': process_peak, 'peak_exclusive_device_delta_mib': delta_peak if exclusive_gpu else None, 'formal_peak_gpu_memory_mib': formal_gpu, 'formal_measurement_basis': formal_gpu_basis, 'query_statuses': sorted(gpu_statuses), 'exclusive_gpu_required': exclusive_gpu, 'interpretation': 'PID-attributed memory is preferred. Exclusive device delta is a declared fallback only for a locked, otherwise idle GPU. WDDM N/A is never converted to zero.'}, 'runtime': {'python': sys.version, 'platform': platform.platform(), 'pid': os.getpid()}, 'files': {'samples': samples_path.name, 'stdout': stdout_path.name, 'stderr': stderr_path.name, 'command': command_path.name}}
    payload['memory']['peak_process_tree_rss_bytes'] = peak_rss if process_sample_count else None
    payload['process_sample_count'] = process_sample_count
    payload['gpu']['device_memory_scope'] = 'sum across all NVIDIA devices visible to nvidia-smi'
    payload['gpu']['pid_samples_complete'] = complete_pid_samples
    if profiler_error is not None:
        payload['failure_class'] = 'PROFILER_ERROR'
        payload['profiler_error'] = profiler_error
    write_json(summary_path, payload)
    return payload

def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--output', type=Path, required=True)
    result.add_argument('--sample-interval-seconds', type=float, default=1.0)
    result.add_argument('--exclusive-gpu', action='store_true')
    result.add_argument('--tee-output', action='store_true')
    result.add_argument('command', nargs=argparse.REMAINDER)
    return result

def main() -> int:
    arguments = parser().parse_args()
    command = arguments.command[1:] if arguments.command[:1] == ['--'] else arguments.command
    try:
        payload = run_profiled_command(command=command, output=arguments.output, sample_interval_seconds=arguments.sample_interval_seconds, exclusive_gpu=arguments.exclusive_gpu, tee_output=arguments.tee_output)
    except (OSError, ProfileError, ValueError) as error:
        print(f'TECHNICAL FAIL: {error}', file=sys.stderr)
        return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return int(payload['target_exit_code'])
if __name__ == '__main__':
    raise SystemExit(main())
