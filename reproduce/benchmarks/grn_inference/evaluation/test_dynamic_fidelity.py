from __future__ import annotations

import importlib.util
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("evaluate_dynamic_fidelity.py")
SPEC = importlib.util.spec_from_file_location("evaluate_dynamic_fidelity", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class Scheme2V3DynamicFidelityTest(unittest.TestCase):
    def test_harmonic_projection_recovers_first_harmonic(self) -> None:
        coefficients = (1.2, -0.7, 0.35)
        values = [MODULE.fourier_weight(coefficients, hour) for hour in MODULE.ZT_HOURS]
        observed = MODULE.harmonic_projection(values)
        for left, right in zip(observed, coefficients):
            self.assertAlmostEqual(left, right)

    def test_circular_distance_wraps_at_twenty_four_hours(self) -> None:
        self.assertAlmostEqual(MODULE.circular_distance_hours(23.0, 1.0), 2.0)
        self.assertAlmostEqual(MODULE.circular_distance_hours(3.0, 15.0), 12.0)

    def test_pearson_profiles(self) -> None:
        self.assertAlmostEqual(MODULE.pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(MODULE.pearson([1, 2, 3], [6, 4, 2]), -1.0)
        self.assertIsNone(MODULE.pearson([1, 1, 1], [1, 2, 3]))

    def test_fisher_z_mean_is_symmetric(self) -> None:
        self.assertAlmostEqual(MODULE._fisher_mean([0.5, -0.5]), 0.0)
        self.assertAlmostEqual(MODULE._fisher_mean([1.0]), 1.0, places=12)

    def test_top_one_percent_is_exact_deterministic_and_does_not_fill_zero(self) -> None:
        universe = [(f"TF{index:03d}", "G") for index in range(200)]
        scores = {
            universe[0]: 2.0,
            universe[2]: 1.0,
            universe[1]: 1.0,
        }
        selected, requested, eligible = MODULE._select_global_top_one_percent(
            universe, scores
        )
        self.assertEqual(requested, 2)
        self.assertEqual(eligible, 3)
        self.assertEqual(selected, [universe[0], universe[1]])
        selected, requested, eligible = MODULE._select_global_top_one_percent(
            universe, {universe[0]: 2.0}
        )
        self.assertEqual((requested, eligible), (2, 1))
        self.assertEqual(selected, [universe[0]])

    def test_flat_prediction_uses_prespecified_penalties(self) -> None:
        edge = ("TF", "G")
        universe = {edge: True}
        gt = {edge: (0.0, 1.0, 0.0)}
        rows, summary = MODULE._evaluate_edges(
            method_id="CellOracle",
            cell_type="CT1",
            universe=universe,
            gt_coefficients=gt,
            global_scores={edge: 1.0},
            trajectories={edge: (0.0,) * 6},
        )
        self.assertEqual(rows[0]["profile_correlation"], 0.0)
        self.assertEqual(rows[0]["circular_acrophase_error_hours"], 12.0)
        self.assertEqual(summary["flat_prediction_count"], 1)
        self.assertEqual(summary["n_H_global_top1_intersect_gt_positive"], 1)

    def test_sign_tolerance_and_concordance(self) -> None:
        self.assertEqual(MODULE._sign(1e-13), 0)
        self.assertEqual(MODULE._sign(-1e-13), 0)
        self.assertEqual(MODULE._sign(1e-6), 1)
        self.assertEqual(MODULE._sign(-1e-6), -1)

    def test_no_global_top_one_percent_gt_hit_is_scientific_na_not_error(self) -> None:
        true_edge = ("TF_TRUE", "G")
        false_edge = ("TF_FALSE", "G")
        rows, summary = MODULE._evaluate_edges(
            method_id="LINGER",
            cell_type="CT1",
            universe={true_edge: True, false_edge: False},
            gt_coefficients={true_edge: (0.0, 1.0, 0.0)},
            global_scores={false_edge: 2.0, true_edge: 0.0},
            trajectories={false_edge: (1.0,) * 6},
        )
        self.assertEqual(rows, [])
        self.assertEqual(summary["scientific_availability"], "NO_GLOBAL_TOP1_GT_HITS")
        self.assertEqual(summary["n_H_global_top1_intersect_gt_positive"], 0)

    def test_nonflat_zero_first_harmonic_receives_twelve_hour_phase_error(self) -> None:
        edge = ("TF", "G")
        second_harmonic = tuple(
            math.cos(4.0 * math.pi * hour / 24.0) for hour in MODULE.ZT_HOURS
        )
        _, summary = MODULE._evaluate_edges(
            method_id="GENIE3",
            cell_type="CT1",
            universe={edge: True},
            gt_coefficients={edge: (0.0, 1.0, 0.0)},
            global_scores={edge: 1.0},
            trajectories={edge: second_harmonic},
        )
        self.assertEqual(summary["circular_acrophase_error_mean_hours"], 12.0)
        self.assertEqual(summary["zero_first_harmonic_nonflat_prediction_count"], 1)

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed in this runtime")
    def test_full_evaluation_writes_required_visualization_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            universe = root / "universe.csv"
            with universe.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "cell_type", "scenario", "seed", "regulator", "target",
                        "is_candidate", "is_primary_evaluation_universe", "is_true_edge",
                    ),
                )
                writer.writeheader()
                for index in range(100):
                    writer.writerow({
                        "cell_type": "CT1",
                        "scenario": "scenario",
                        "seed": "42",
                        "regulator": f"TF{index:03d}",
                        "target": "G",
                        "is_candidate": "true",
                        "is_primary_evaluation_universe": "true",
                        "is_true_edge": "true" if index == 0 else "false",
                    })
            gt_root = root / "gt" / "CT1"
            gt_root.mkdir(parents=True)
            with (gt_root / "gt_edges.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("source", "target", "beta0_gt", "beta_cos_gt", "beta_sin_gt"),
                )
                writer.writeheader()
                writer.writerow({
                    "source": "TF000", "target": "G", "beta0_gt": 0.0,
                    "beta_cos_gt": 1.0, "beta_sin_gt": 0.0,
                })
            global_prediction = root / "global.csv"
            trajectory_prediction = root / "trajectory.csv"
            with global_prediction.open("w", encoding="utf-8", newline="") as global_handle, trajectory_prediction.open("w", encoding="utf-8", newline="") as trajectory_handle:
                global_writer = csv.DictWriter(global_handle, fieldnames=("source", "target", "score"))
                trajectory_writer = csv.DictWriter(
                    trajectory_handle,
                    fieldnames=("source", "target", *[f"ZT{hour}" for hour in MODULE.ZT_HOURS]),
                )
                global_writer.writeheader()
                trajectory_writer.writeheader()
                for index in range(100):
                    source = f"TF{index:03d}"
                    global_writer.writerow({"source": source, "target": "G", "score": 100 - index})
                    trajectory_writer.writerow({
                        "source": source,
                        "target": "G",
                        **{
                            f"ZT{hour}": math.cos(2.0 * math.pi * hour / 24.0)
                            for hour in MODULE.ZT_HOURS
                        },
                    })
            palette = root / "palette.json"
            colors = root / "colors.json"
            palette.write_text(
                json.dumps({"palette_version": "test", "zeitgeber_time": {}}),
                encoding="utf-8",
            )
            colors.write_text(
                json.dumps({"palette_version": "test", "methods": {"circaGRN": "#374e55"}}),
                encoding="utf-8",
            )
            output = root / "output"
            result = MODULE.main([
                "--availability", "evaluate",
                "--method-id", "circaGRN",
                "--cell-type", "CT1",
                "--palette", str(palette),
                "--method-colors", str(colors),
                "--universe", str(universe),
                "--gt-root", str(root / "gt"),
                "--global-prediction", str(global_prediction),
                "--trajectory-prediction", str(trajectory_prediction),
                "--scenario", "scenario",
                "--seed", "42",
                "--output", str(output),
            ])
            self.assertEqual(result, 0)
            for name in (
                "checkpoint_figure.svg", "checkpoint_figure.pdf", "checkpoint_figure.png", "source_data.csv",
                "figure_manifest.json", "visual_qa_report.json", "decision.md",
            ):
                self.assertTrue((output / "visualization" / name).is_file(), name)
            figure_manifest = json.loads(
                (output / "visualization" / "figure_manifest.json").read_text(encoding="utf-8")
            )
            self.assertIsNone(figure_manifest["authorized_next_stage"])
            self.assertIn("checkpoint_figure.pdf", figure_manifest["outputs"])
            with (output / "dynamic_fidelity_summary.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                summary = next(csv.DictReader(handle))
            self.assertEqual(summary["n_H_global_top1_intersect_gt_positive"], "1")
            self.assertAlmostEqual(
                float(summary["six_zt_profile_correlation_fisher_z_mean"]), 1.0
            )

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed in this runtime")
    def test_na_mode_writes_explicit_dictys_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            palette = root / "palette.json"
            colors = root / "colors.json"
            palette.write_text(
                json.dumps({"palette_version": "test", "zeitgeber_time": {}}),
                encoding="utf-8",
            )
            colors.write_text(
                json.dumps({"palette_version": "test", "methods": {"Dictys": "#6a6599"}}),
                encoding="utf-8",
            )
            output = root / "na"
            result = MODULE.main([
                "--availability", "na",
                "--method-id", "Dictys",
                "--cell-type", "CT1",
                "--palette", str(palette),
                "--method-colors", str(colors),
                "--na-reason", "missing accepted Global output",
                "--output", str(output),
            ])
            self.assertEqual(result, 0)
            manifest = json.loads(
                (output / "dynamic_fidelity_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["scientific_availability"], "NA")
            self.assertEqual(
                manifest["summary"]["na_reason"], "missing accepted Global output"
            )


if __name__ == "__main__":
    unittest.main()
