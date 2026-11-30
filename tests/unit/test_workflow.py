import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from chronoregnet.workflows.runner import load_workflow, run


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.path = self.root / "workflow.json"
        self.config = {"output_dir": "control", "steps": [
            {"name": "phase", "command": ["phase", "infer", "--out", "inference"],
             "expected_outputs": ["inference/phase.csv"]}
        ]}

    def write_config(self):
        self.path.write_text(json.dumps(self.config), encoding="utf-8")

    def test_check_only_does_not_create_run_or_execute(self):
        self.write_config()
        with patch("chronoregnet.workflows.runner.subprocess.run") as execute:
            self.assertEqual(run(self.path, check_only=True), 0)
        execute.assert_not_called()
        self.assertFalse((self.root / "control").exists())

    def test_command_failure_stops_following_steps(self):
        self.config["steps"].append({"name": "pool", "command": ["pool"], "expected_outputs": ["pool.npz"]})
        self.write_config()
        with patch("chronoregnet.workflows.runner.subprocess.run", return_value=subprocess.CompletedProcess([], 3)) as execute:
            with self.assertRaisesRegex(RuntimeError, "failed with code 3"):
                run(self.path)
        execute.assert_called_once()
        result = json.loads((self.root / "control/workflow_manifest.json").read_text())
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(len(result["steps"]), 1)

    def test_missing_output_is_not_success(self):
        self.write_config()
        with patch("chronoregnet.workflows.runner.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaises(FileNotFoundError):
                run(self.path)
        result = json.loads((self.root / "control/workflow_manifest.json").read_text())
        self.assertEqual(result["status"], "FAILED")

    def test_success_records_exact_output_identity(self):
        self.write_config()
        def execute(*args, **kwargs):
            (self.root / "inference").mkdir()
            (self.root / "inference/phase.csv").write_bytes(b"phase\n0.5\n")
            self.assertEqual(kwargs["cwd"], self.root)
            return subprocess.CompletedProcess([], 0)
        with patch("chronoregnet.workflows.runner.subprocess.run", side_effect=execute):
            self.assertEqual(run(self.path), 0)
        result = json.loads((self.root / "control/workflow_manifest.json").read_text())
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["steps"][0]["outputs"][0]["sha256"], hashlib.sha256(b"phase\n0.5\n").hexdigest())
        with self.assertRaises(FileExistsError):
            run(self.path)

    def test_no_recursive_workflow_or_shell_commands(self):
        for command in (["run", "--config", "recursive.json"], ["python", "custom.py"], ["phase;rm"]):
            with self.subTest(command=command):
                self.config["steps"][0]["command"] = command
                self.write_config()
                with self.assertRaisesRegex(ValueError, "Unsupported workflow command"):
                    load_workflow(self.path)

    def test_stale_output_is_rejected_before_execution(self):
        self.write_config()
        (self.root / "inference").mkdir()
        (self.root / "inference/phase.csv").write_text("old result", encoding="utf-8")
        with patch("chronoregnet.workflows.runner.subprocess.run") as execute:
            with self.assertRaises(FileExistsError):
                run(self.path)
        execute.assert_not_called()
