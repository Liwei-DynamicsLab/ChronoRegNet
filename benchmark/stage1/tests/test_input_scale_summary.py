"""Contract test for the 4x4 v31 input-scale summary and evidence bundle."""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "efficiency"))

from efficiency_summary import summarize
from benchmark_core import sha256_file


SIZES = (60, 600, 6_000, 10_000)
METHODS = (
    ("clockvae", "ClockVAE"),
    ("tempo", "Tempo"),
    ("cyclum", "Cyclum"),
    ("cyclops", "CYCLOPS"),
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="stage1_input_scale_summary_"))
    try:
        run_root = workspace / "runs"
        for size in SIZES:
            input_path = workspace / f"input_{size}.bin"
            truth_path = workspace / f"truth_{size}.bin"
            input_path.write_bytes(str(size).encode())
            truth_path.write_bytes(("truth" + str(size)).encode())
            for method_index, (slug, display_name) in enumerate(METHODS):
                run = run_root / f"N{size:05d}" / slug
                evaluation = run / "evaluation"
                profile = Path(f"{run}.resource")
                evaluation.mkdir(parents=True)
                profile.mkdir()
                prediction_path = run / "predictions.csv"
                prediction_path.write_text("row_id,pred_phase_rad\na,0\nb,1\n", encoding="utf-8")
                _write_json(
                    run / "method_manifest.json",
                    {
                        "technical_status": "PASS",
                        "inputs": {"method_input": {"path": str(input_path), "sha256": sha256_file(input_path)}},
                        "outputs": {"predictions.csv": {"sha256": sha256_file(prediction_path)}},
                    },
                )
                _write_json(
                    evaluation / "evaluation_manifest.json",
                    {
                        "technical_status": "PASS",
                        "truth": {"path": str(truth_path), "sha256": sha256_file(truth_path)},
                    },
                )
                _write_json(
                    evaluation / "metrics.json",
                    {
                        "method": display_name,
                        "primary": {
                            "n_cells": size,
                            "circular_mae_h": 1.0 + method_index / 10 + 60 / size,
                            "circular_rmse_h": 1.2 + method_index / 10,
                            "circular_medae_h": 0.9 + method_index / 10,
                            "circular_correlation": 0.7 - method_index / 20,
                            "phase_coverage_entropy_24bin": 0.8,
                            "circular_mae_h_ci_low": 0.9 + method_index / 10,
                            "circular_mae_h_ci_high": 1.1 + method_index / 10 + 60 / size,
                        },
                    },
                )
                _write_json(
                    profile / "resource_profile.json",
                    {
                        "technical_status": "PASS",
                        "wall_time_seconds": float(size / 10 + method_index),
                        "peak_process_tree_rss_bytes": 1024**3,
                        "peak_process_tree_cpu_percent": 100.0 + method_index,
                        "peak_process_tree_gpu_memory_mib": 1024 if slug == "clockvae" else 0,
                        "peak_device_gpu_utilization_percent": 80 if slug == "clockvae" else 0,
                        "cpu_ram_status": "RECORDED",
                        "cpu_sampling_scope": "sampled_process_tree_persistent_handles_v2",
                        "cpu_status": "RECORDED",
                        "gpu_memory_scope": "sampled_process_tree_only_v2",
                        "gpu_memory_status": "RECORDED_SAMPLED_MAX",
                    },
                )
                for name in ("source_data.csv", "metrics_by_group.csv"):
                    (evaluation / name).write_text("fixture,value\na,1\n", encoding="utf-8")
                manifest_path = evaluation / "evaluation_manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["prediction"] = {"path": str(prediction_path), "sha256": sha256_file(prediction_path)}
                manifest["outputs"] = {name: {"sha256": sha256_file(evaluation/name)}
                    for name in ("metrics.json", "source_data.csv", "metrics_by_group.csv")}
                _write_json(manifest_path, manifest)
        palette = workspace / "palette.json"
        _write_json(
            palette,
            {
                "palette_version": "test",
                "palette": {
                    "C1": "#FB5A3E",
                    "C3": "#6EB17E",
                    "C4": "#038584",
                    "C5": "#385581",
                    "gray_dark": "#5C5C5C",
                    "gray_light": "#E8E8E8",
                },
            },
        )
        output = summarize(run_root, workspace / "summary", palette, SIZES)
        source = output / "visualization" / "source_data.csv"
        with source.open("r", encoding="utf-8", newline="") as handle:
            assert len(list(csv.DictReader(handle))) == 16
        for stem in (
            "checkpoint_figure",
            "phase_recovery_mae",
            "phase_concordance",
            "wall_time",
            "peak_host_rss",
        ):
            for extension in ("svg", "png", "pdf"):
                assert (output / "visualization" / f"{stem}.{extension}").is_file()
        for stem in ("peak_cpu", "peak_gpu_memory"):
            for extension in ("svg", "png", "pdf"):
                assert not (output / "visualization" / f"{stem}.{extension}").exists()
        for name in ("figure_manifest.json", "visual_qa_report.json", "decision.md"):
            assert (output / "visualization" / name).is_file()
    finally:
        shutil.rmtree(workspace)
    print("Stage1 input-scale summary contract test: PASS")


if __name__ == "__main__":
    main()
