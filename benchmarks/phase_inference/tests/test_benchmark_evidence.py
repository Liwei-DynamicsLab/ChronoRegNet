"""Regression test for a compact, palette-governed single-method evidence figure."""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_benchmark_evidence import build


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="stage1_evidence_test_"))
    try:
        evaluation = workspace / "evaluation"
        evaluation.mkdir()
        with (evaluation / "source_data.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["row_id", "cell_type_id", "sample_zt", "true_phase_rad", "true_h", "pred_phase_rad", "pred_h", "circular_error_h", "kappa"],
            )
            writer.writeheader()
            writer.writerows(
                [
                    {"row_id": "a", "cell_type_id": 0, "sample_zt": 0, "true_phase_rad": 0.0, "true_h": 0.0, "pred_phase_rad": 0.0, "pred_h": 0.0, "circular_error_h": 0.0, "kappa": 1.0},
                    {"row_id": "b", "cell_type_id": 0, "sample_zt": 4, "true_phase_rad": 1.0, "true_h": 4.0, "pred_phase_rad": 1.0, "pred_h": 4.0, "circular_error_h": 0.0, "kappa": 1.0},
                ]
            )
        (evaluation / "metrics.json").write_text(json.dumps({"primary": {"circular_mae_h": 0.0}}), encoding="utf-8")
        (evaluation / "metrics_by_group.csv").write_text("group,n\noverall,2\n", encoding="utf-8")
        palette = workspace / "palette.json"
        palette.write_text(json.dumps({"palette_version": "test", "palette": {"C1": "#FB5A3E", "C2": "#FBB03B", "C3": "#6EB17E", "C5": "#385581", "gray_dark": "#5C5C5C"}}), encoding="utf-8")
        output = build({"ClockVAE": evaluation}, workspace / "visualization", palette)
        manifest = json.loads((output / "figure_manifest.json").read_text(encoding="utf-8"))
        assert manifest["parameters"]["layout"] == {"rows": 1, "columns": 1}
        assert manifest["parameters"]["method_colors"] == {"ClockVAE": "#FB5A3E"}
        for name in ("checkpoint_figure.svg", "checkpoint_figure.png", "checkpoint_figure.pdf", "visual_qa_report.json", "decision.md"):
            assert (output / name).is_file()
    finally:
        shutil.rmtree(workspace)
    print("Stage1 compact evidence figure test: PASS")


if __name__ == "__main__":
    main()
