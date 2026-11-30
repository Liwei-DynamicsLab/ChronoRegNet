import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation/support/src'))
from circagrn_benchmark import metrics
import profile_command as profile


class MetricTests(unittest.TestCase):
    def test_fractional_labels_rejected(self):
        for value in (0.1, -0.1, 1.1, '1', math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                metrics.average_precision([0, value], [0.2, 0.8])

    def test_ties(self):
        self.assertEqual(metrics.average_precision([0, 1, 1, 0], [1, 1, 1, 1]), 0.5)
        self.assertEqual(metrics.roc_auc([0, 1, 1, 0], [1, 1, 1, 1]), 0.5)
        self.assertEqual(metrics.expected_precision_enrichment([0, 1, 1, 0], [1, 1, 1, 1])['epr'], 1)

    def test_known_ranking(self):
        self.assertAlmostEqual(metrics.average_precision([1, 0, 1, 0], [4, 3, 2, 1]), 5 / 6)
        self.assertEqual(metrics.roc_auc([1, 0, 1, 0], [4, 3, 2, 1]), 0.75)


class ResourceTests(unittest.TestCase):
    def test_gpu_unknown_is_not_zero(self):
        for text in ('', '9, 100', '1, N/A', '1, -2', 'malformed', '1, 4\n2, N/A'):
            with self.subTest(text=text):
                self.assertIsNone(profile.parse_nvidia_smi_process_memory(text, process_ids={1, 2}))

    def test_gpu_real_zero_and_multiple_devices(self):
        self.assertEqual(profile.parse_nvidia_smi_process_memory('1, 0', process_ids={1}), 0)
        self.assertEqual(profile.parse_nvidia_smi_process_memory('1, 20\n1, 10\n99, N/A', process_ids={1}), 30)

    def test_persistent_cpu_handle_and_pid_reuse(self):
        class FakeError(Exception):
            pass
        class Psutil:
            Error = FakeError
        class Process:
            def __init__(self, stamp):
                self.pid, self.stamp, self.calls = 5, stamp, 0
            def children(self, recursive):
                return []
            def create_time(self):
                return self.stamp
            def cpu_percent(self, interval):
                self.calls += 1
        first, second, reused = Process(1), Process(1), Process(2)
        cache = {}
        self.assertFalse(profile._process_tree(first, Psutil, cache)[0][1])
        handle, known = profile._process_tree(second, Psutil, cache)[0]
        self.assertIs(handle, first)
        self.assertTrue(known)
        self.assertEqual(second.calls, 0)
        handle, known = profile._process_tree(reused, Psutil, cache)[0]
        self.assertIs(handle, reused)
        self.assertFalse(known)

    def test_interval_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for interval in (0, -1, math.nan, math.inf):
                with self.subTest(interval=interval), self.assertRaises(profile.ProfileError):
                    profile.run_profiled_command(command=[sys.executable, '-V'],
                                                 resource_output=Path(tmp) / 'r.json', sample_interval_seconds=interval)

    def test_fast_exit_unknown_samples_and_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(profile, '_sample_gpu_memory_mib', return_value=('unavailable', None)):
            path = Path(tmp) / 'r.json'
            result = profile.run_profiled_command(command=[sys.executable, '-I', '-c', 'raise SystemExit(7)'],
                                                 resource_output=path, sample_interval_seconds=5)
            self.assertEqual(result['target_exit_code'], 7)
            self.assertEqual(result['sample_count'], 0)
            self.assertIsNone(result['cpu']['peak_process_tree_percent'])
            self.assertIsNone(result['memory']['peak_process_tree_rss_bytes'])
            self.assertIsNone(result['gpu']['peak_process_tree_memory_mib'])
            self.assertLess(result['wall_time_seconds'], 5)
            self.assertEqual(json.loads(path.read_text()), result)
            with self.assertRaises(profile.ProfileError):
                profile.run_profiled_command(command=[sys.executable, '-V'], resource_output=path, sample_interval_seconds=1)

    def test_gpu_query_delay_excluded_from_target_wall_time(self):
        def slow_gpu(_):
            time.sleep(0.7)
            return 'unavailable', None
        with tempfile.TemporaryDirectory() as tmp, patch.object(profile, '_sample_gpu_memory_mib', side_effect=slow_gpu):
            result = profile.run_profiled_command(
                command=[sys.executable, '-I', '-c', 'import time; time.sleep(0.3)'],
                resource_output=Path(tmp) / 'r.json', sample_interval_seconds=0.05)
            self.assertLess(result['wall_time_seconds'] + 0.1, result['profiler_elapsed_seconds'])
            self.assertGreater(result['memory']['peak_process_tree_rss_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
