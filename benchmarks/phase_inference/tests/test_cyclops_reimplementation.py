"""Small no-truth interface test for the conditional CYCLOPS fallback."""
from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "methods" / "cyclops" / "run_cyclops_reimplementation.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("cyclops_reimplementation", RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load CYCLOPS reimplementation runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="cyclops_reimplementation_test_"))
    try:
        n_cells = 48
        phase = np.linspace(0, 2 * np.pi, n_cells, endpoint=False)
        rng = np.random.default_rng(2026)
        signal = np.column_stack(
            [
                8 + 3 * np.cos(phase),
                8 + 3 * np.cos(phase - 0.8),
                8 + 3 * np.cos(phase - 1.6),
                4 + rng.random(n_cells),
            ]
        )
        raw = np.rint(np.maximum(signal, 0)).astype(np.int32)
        method_input = workspace / "method_input.npz"
        np.savez_compressed(
            method_input,
            row_id=np.asarray([f"cell_{index:03d}" for index in range(n_cells)]),
            x_rna=np.log1p(raw).astype(np.float32),
            x_rna_raw=raw.astype(np.float32),
            x_atac=np.log1p(raw + 1).astype(np.float32),
            cell_type_id=np.zeros(n_cells, dtype=np.int16),
            condition_id=np.zeros(n_cells, dtype=np.int16),
        )
        genes = workspace / "gene_names.txt"
        genes.write_text("Arntl\nClock\nNpas2\nOther\n", encoding="utf-8")
        prior = workspace / "prior.tsv"
        prior.write_text(
            "gene\tacrophase_rad\tweight\nArntl\t0.0\t1.0\nClock\t0.8\t1.0\nNpas2\t1.6\t1.0\n",
            encoding="utf-8",
        )
        runner = load_runner()
        output = runner.run_cyclops_reimplementation(
            method_input, genes, prior, workspace / "output", 1, 3, 2, 1e-3, 2026, "cpu"
        )
        with (output / "predictions.csv").open(encoding="utf-8", newline="") as handle:
            predictions = list(csv.DictReader(handle))
        assert len(predictions) == n_cells
        assert {row["row_id"] for row in predictions} == {f"cell_{index:03d}" for index in range(n_cells)}
        assert np.isfinite([float(row["pred_phase_rad"]) for row in predictions]).all()
        manifest = json.loads((output / "method_manifest.json").read_text(encoding="utf-8"))
        assert manifest["method"] == "CYCLOPS-reimplementation"
        assert manifest["official_cyclops"] is False and manifest["truth_used"] is False
        assert manifest["algorithm_origin"]["v31_adaptation"].startswith("gene-name")
        try:
            runner.run_cyclops_reimplementation(method_input, genes, prior, output, 1, 1, 2, 1e-3, 1, "cpu")
        except FileExistsError:
            pass
        else:
            raise AssertionError("CYCLOPS reimplementation must refuse to overwrite an output")
    finally:
        shutil.rmtree(workspace)
    print("CYCLOPS reimplementation interface test: PASS")


if __name__ == "__main__":
    main()
