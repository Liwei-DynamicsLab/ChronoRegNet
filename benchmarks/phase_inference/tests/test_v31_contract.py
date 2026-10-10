"""Fast contract test: data isolation, row alignment, circular evaluation, no overwrite."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "efficiency"))

from benchmark_core import load_method_input, load_truth, read_predictions, write_predictions
from evaluate_predictions import evaluate
from run_scalability import materialize_nested_scale_cohorts, validate_scale_cohorts
from prepare_v31_cohort import build_cohort


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="stage1_benchmark_contract_"))
    try:
        n_cells, n_features = 96, 6
        theta = np.linspace(0.0, 2 * np.pi, n_cells, endpoint=False)
        raw = np.arange(n_cells * n_features, dtype=np.int32).reshape(n_cells, n_features) % 9
        source = workspace / "val_data.npz"
        np.savez_compressed(
            source,
            x_rna=np.log1p(raw).astype(np.float32),
            x_rna_raw=raw.astype(np.float32),
            x_atac=np.log1p(raw + 1).astype(np.float32),
            theta_true=theta,
            t_true_h=theta / (2 * np.pi) * 24.0,
            cell_type_id=np.repeat(np.arange(4), 24),
            sample_id=np.arange(n_cells),
            sample_zt=np.tile(np.repeat(np.arange(0, 24, 4), 4), 4),
            condition_id=np.zeros(n_cells, dtype=np.int16),
        )
        genes = workspace / "gene_names.txt"
        genes.write_text("\n".join(f"Gene{index}" for index in range(n_features)) + "\n", encoding="utf-8")
        checkpoint = workspace / "best_model.pt"
        checkpoint.write_bytes(b"test checkpoint only")
        cohort = build_cohort(source, genes, checkpoint, workspace / "cohort", n_cells, n_features)
        method_input = load_method_input(cohort / "method_input.npz")
        truth = load_truth(cohort / "evaluation_truth.npz")
        assert "theta_true" not in method_input and "sample_zt" not in method_input
        assert method_input["row_id"].tolist() == truth["row_id"].tolist()
        manifest = json.loads((cohort / "input_manifest.json").read_text(encoding="utf-8"))
        assert manifest["technical_status"] == "PASS"
        scale = materialize_nested_scale_cohorts(
            cohort,
            workspace / "input_scale",
            sizes=(60, 72, 96),
            selection_key=2026,
        )
        validate_scale_cohorts(scale, sizes=(60, 72, 96))
        previous: set[str] = set()
        for size in (60, 72, 96):
            method_scale = load_method_input(scale / f"n_{size:05d}" / "method_input.npz")
            truth_scale = load_truth(scale / f"n_{size:05d}" / "evaluation_truth.npz")
            assert len(method_scale["row_id"]) == size
            assert method_scale["row_id"].tolist() == truth_scale["row_id"].tolist()
            assert "theta_true" not in method_scale and "sample_zt" not in method_scale
            for cell_type in range(4):
                for sample_zt in range(0, 24, 4):
                    assert int(
                        np.sum(
                            (truth_scale["cell_type_id"] == cell_type)
                            & (truth_scale["sample_zt"] == sample_zt)
                        )
                    ) >= 2
            current = set(str(value) for value in method_scale["row_id"])
            assert previous <= current
            previous = current
        try:
            materialize_nested_scale_cohorts(
                cohort,
                scale,
                sizes=(60, 72, 96),
                selection_key=2026,
            )
        except FileExistsError:
            pass
        else:
            raise AssertionError("Input-scale materialization must reject overwrite")
        prediction = workspace / "perfect_prediction.csv"
        write_predictions(prediction, truth["row_id"], truth["theta_true"])
        parsed = read_predictions(prediction, truth["row_id"])
        assert np.allclose(parsed["pred_phase_rad"], truth["theta_true"])
        evaluation = evaluate(cohort / "evaluation_truth.npz", prediction, "unit_test", workspace / "evaluation", 25, 2026)
        metrics = json.loads((evaluation / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["primary"]["circular_mae_h"] < 1e-8
        try:
            evaluate(cohort / "evaluation_truth.npz", prediction, "unit_test", evaluation, 2, 1)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Evaluator must refuse to overwrite an existing output")
    finally:
        shutil.rmtree(workspace)
    print("Stage1 v31 benchmark contract test: PASS")


if __name__ == "__main__":
    main()
