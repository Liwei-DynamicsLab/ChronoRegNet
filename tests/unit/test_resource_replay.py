import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parents[2] / "reproduce/experiments/resource_scaling"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


profile = load("profile_resources")
prepare = load("prepare_inputs")
with patch.dict(sys.modules, {"profile_resources": profile}):
    campaign = load("run_campaign")
with patch.dict(sys.modules, {"profile_resources": profile, "run_campaign": campaign}):
    summary = load("summarize")


class ResourceReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_registry_requires_the_frozen_design_and_safe_identity(self):
        rows = campaign.registry_rows(SCRIPT_ROOT / "task_registry.csv")
        self.assertEqual(len(rows), 8)
        for key, value in (("run_id", "../outside"), ("seed", "42"), ("cells_total", "501")):
            changed = [dict(row) for row in rows]
            changed[0][key] = value
            path = self.root / "registry.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(changed)
            with self.subTest(key=key), self.assertRaises(campaign.CampaignError):
                campaign.registry_rows(path)

    def test_selected_runner_is_the_registered_file(self):
        stage2 = self.root / "stage2"
        stage2.mkdir()
        runner = stage2 / "run_stage2.py"
        runner.write_text("pass\n", encoding="utf-8")
        identity = {"files": {"stage2/run_stage2.py": campaign.file_record(runner)}}
        campaign.verify_runtime(runner, identity)
        alternate = stage2 / "alternate.py"
        alternate.write_text("pass\n", encoding="utf-8")
        with self.assertRaises(campaign.CampaignError):
            campaign.verify_runtime(alternate, identity)
        runner.write_text("print(1)\n", encoding="utf-8")
        with self.assertRaises(campaign.CampaignError):
            campaign.verify_runtime(runner, identity)

    def test_interrupted_fit_does_not_report_partial_attempt_time(self):
        task = self.root / "task"
        checkpoint = task / "stage2/unit_000/module_b/latest.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"incomplete")
        arguments = SimpleNamespace(base_input=self.root, prepared=self.root)
        row = {"genes": "2000"}
        with patch.object(campaign, "prepare_task_inputs", return_value=(self.root, {})), \
                patch.object(campaign, "run_profiled_command") as execute:
            with self.assertRaisesRegex(campaign.CampaignError, "end-to-end timing"):
                campaign.run_one(arguments, row, task, 500)
        execute.assert_not_called()

    def test_phase_units_are_not_silently_wrapped(self):
        for phase in (np.array([np.nan]), np.array([-0.1]), np.array([6.4]), np.ones((2, 2))):
            with self.subTest(phase=phase), self.assertRaises(prepare.PreparationError):
                prepare.hours_from_phase(phase)
        np.testing.assert_allclose(prepare.hours_from_phase(np.array([0, np.pi])), [0, 12])

    def test_missing_gpu_components_never_become_partial_measurements(self):
        self.assertEqual(profile.parse_compute_processes("10, 100\n11, N/A", {10, 11}), ("PID_PARTIAL_MEMORY_NA", None))
        self.assertEqual(profile.parse_compute_processes("10, unknown", {10})[1], None)
        self.assertIsNone(profile.parse_gpu_device_used("100\nN/A"))
        self.assertEqual(profile.parse_gpu_device_used("100\n200"), 300)

    def test_tracked_child_keeps_cpu_sampling_state(self):
        def process(pid, start):
            return SimpleNamespace(pid=pid, create_time=lambda: start, is_running=lambda: True)
        original = process(2, 12)
        rediscovered = process(2, 12)
        root = process(1, 10)
        root.children = lambda recursive: [rediscovered]
        tracked = {2: original}
        profile._live_tree(root, tracked, SimpleNamespace(Error=RuntimeError))
        self.assertIs(tracked[2], original)
        rediscovered.create_time = lambda: 14
        profile._live_tree(root, tracked, SimpleNamespace(Error=RuntimeError))
        self.assertIs(tracked[2], rediscovered)

    def test_summary_rejects_unreviewed_task_before_rendering(self):
        registry = SCRIPT_ROOT / "task_registry.csv"
        row = campaign.registry_rows(registry)[0]
        task_root = self.root / "runs" / row["run_id"]
        (task_root / "visualization").mkdir(parents=True)
        task = {"technical_status": "PASS", "epochs": 500, "run_id": row["run_id"],
                "seed": 2026, "cells": int(row["cells_total"]), "genes": int(row["genes"])}
        task_path = task_root / "task_manifest.json"
        task_path.write_text(json.dumps(task), encoding="utf-8")
        (task_root / "visualization/visual_qa_report.json").write_text('{"manual_review_status":"PENDING"}', encoding="utf-8")
        state = {"technical_status": "PASS", "n_completed": 8, "mode": "primary", "epochs": 500,
                 "input_hashes": {"registry": campaign.file_record(registry)},
                 "completed_tasks": [{"run_id": row["run_id"], "task_manifest": campaign.file_record(task_path)}]}
        (self.root / "campaign_manifest.json").write_text(json.dumps(state), encoding="utf-8")
        output = self.root / "summary"
        with patch.object(sys, "argv", ["summarize.py", "--registry", str(registry), "--training", str(self.root), "--output", str(output)]):
            with self.assertRaisesRegex(summary.FinalizationError, "visual review is pending"):
                summary.main()
        self.assertFalse(output.exists())
