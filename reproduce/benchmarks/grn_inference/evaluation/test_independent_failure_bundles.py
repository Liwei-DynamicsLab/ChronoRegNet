from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import run_method_evaluation as v3
import evaluate_dynamic_fidelity as dynamic
import evaluate_threshold_metrics as threshold


REQUIRED = (
    "checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png",
    "source_data.csv", "figure_manifest.json", "visual_qa_report.json", "decision.md",
)


def _fake_matplotlib() -> dict[str, types.ModuleType]:
    matplotlib = types.ModuleType("matplotlib")
    pyplot = types.ModuleType("matplotlib.pyplot")
    matplotlib.use = MagicMock()
    matplotlib.pyplot = pyplot
    pyplot.rcParams = {}
    figure = MagicMock()

    def savefig(path: Path, **kwargs: object) -> None:
        if path.suffix == ".png":
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 8 + struct.pack(">II", 2160, 720))
        elif path.suffix == ".pdf":
            path.write_bytes(b"%PDF-1.4\nfixture")
        else:
            path.write_bytes(b"<svg>fixture</svg>")

    figure.savefig.side_effect = savefig
    pyplot.subplots = MagicMock(return_value=(figure, MagicMock()))
    pyplot.close = MagicMock()
    return {"matplotlib": matplotlib, "matplotlib.pyplot": pyplot}


def _assert_failure_bundle(test: unittest.TestCase, output: Path) -> None:
    visualization = output / "visualization"
    for name in REQUIRED:
        test.assertTrue((visualization / name).is_file(), name)
    manifest = json.loads((visualization / "figure_manifest.json").read_text(encoding="utf-8"))
    qa = json.loads((visualization / "visual_qa_report.json").read_text(encoding="utf-8"))
    test.assertEqual(manifest["stage_decision"], "FAIL")
    test.assertIsNone(manifest["authorized_next_stage"])
    test.assertEqual(qa["technical_status"], "FAIL")
    test.assertEqual(qa["png_dimensions"], [2160, 720])
    test.assertIn("FAIL", (visualization / "decision.md").read_text(encoding="utf-8"))


class IndependentFailureBundleTests(unittest.TestCase):
    def test_threshold_preflight_failure_writes_seven_piece_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "threshold"
            with patch.dict(sys.modules, _fake_matplotlib()):
                with self.assertRaises(threshold.ThresholdMetricError):
                    threshold.main([
                        "--universe", str(Path(directory) / "missing.csv"),
                        "--prediction", str(Path(directory) / "missing_predictions.csv"),
                        "--method-id", "GENIE3", "--method-kind", "score_only",
                        "--cell-type", "CT1", "--selection-policy", "global_rms",
                        "--palette", str(Path(directory) / "missing_palette.json"),
                        "--method-colors", str(Path(directory) / "missing_colors.json"),
                        "--output", str(output),
                    ])
            _assert_failure_bundle(self, output)
            top = json.loads((output / "threshold_metrics_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(top["technical_status"], "FAIL")

    def test_dynamic_interruption_preserves_partial_figure_and_numeric_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            palette = root / "palette.json"
            colors = root / "colors.json"
            palette.write_text('{"palette_version":"test","semantic":{"fail":"#B22222"}}', encoding="utf-8")
            colors.write_text('{"palette_version":"test","methods":{"Dictys":"#675E8B"}}', encoding="utf-8")
            output = root / "dynamic"

            def interrupt(*args: object, **kwargs: object) -> None:
                (output / "visualization" / "checkpoint_figure.svg").write_bytes(b"partial svg")
                raise KeyboardInterrupt()

            with patch.object(dynamic, "_plot_checkpoint", side_effect=interrupt), patch.dict(sys.modules, _fake_matplotlib()):
                with self.assertRaises(KeyboardInterrupt):
                    dynamic.main([
                        "--availability", "na", "--method-id", "Dictys", "--cell-type", "CT1",
                        "--palette", str(palette), "--method-colors", str(colors),
                        "--na-reason", "no registered Global output", "--output", str(output),
                    ])
            _assert_failure_bundle(self, output)
            self.assertEqual(
                (output / "diagnostics" / "visualization_before_failure" / "checkpoint_figure.svg").read_bytes(),
                b"partial svg",
            )
            self.assertTrue((output / "dynamic_fidelity_summary.csv").is_file())
            top = json.loads((output / "dynamic_fidelity_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(top["technical_status"], "FAIL")

    def test_v3_subprocess_failure_archives_prior_success_without_running_core(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = {}
            for name in ("universe", "prediction", "palette", "colors"):
                path = root / f"{name}.txt"
                path.write_text("{}" if name in {"palette", "colors"} else "fixture", encoding="utf-8")
                inputs[name] = path
            output = root / "v3"

            def fail_stream(command: list[str], log_path: Path, label: str) -> float:
                visualization = output / "visualization"
                visualization.mkdir()
                (visualization / "decision.md").write_bytes(b"old PASS")
                raise v3.V3TaskError("fixture process failed")

            with patch.object(v3, "_stream", side_effect=fail_stream), patch.dict(sys.modules, _fake_matplotlib()):
                with self.assertRaises(v3.V3TaskError):
                    v3.main([
                        "--core-python", sys.executable,
                        "--universe", str(inputs["universe"]),
                        "--prediction", str(inputs["prediction"]),
                        "--method-id", "GENIE3", "--method-kind", "score_only",
                        "--cell-type", "CT1", "--selection-policy", "global_rms",
                        "--palette", str(inputs["palette"]),
                        "--method-colors", str(inputs["colors"]),
                        "--new-method-without-v2", "--output", str(output),
                    ])
            _assert_failure_bundle(self, output)
            self.assertEqual(
                (output / "diagnostics" / "visualization_before_failure" / "decision.md").read_bytes(),
                b"old PASS",
            )
            top = json.loads((output / "task_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(top["technical_status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
