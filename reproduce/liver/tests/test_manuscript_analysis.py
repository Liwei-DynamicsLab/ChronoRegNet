"""Small regressions for the current liver analysis."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import klf10
import programs
import target_sets


class ProgramTests(unittest.TestCase):
    def test_boundaries_and_invalid_hours(self):
        hours = [0, 7.99, 8, 11.999, 12, 19.75, 20, 23.99]
        np.testing.assert_array_equal(target_sets.peak_modes(hours),
                                      ["Light dominant"] * 4 + ["Dark dominant"] * 4)
        for bad in [-.1, 24., np.nan, np.inf]:
            with self.assertRaises(ValueError):
                target_sets.peak_modes([bad])

    def test_extrema_and_equal_strength_tie(self):
        edges = pd.DataFrame(dict(cell_type=["Hep.PV"] * 2, tf=["A"] * 2, target=["x", "y"],
                                  mesor=[0, 0], cosine=[1, -1], sine=[0, 0]))
        labeled = programs.extrema(edges)
        np.testing.assert_allclose(labeled.peak_hour, [0, 12])
        tf = programs.summarize(labeled).iloc[0]
        self.assertEqual(tf.tf_subgroup, "Light dominant")
        self.assertAlmostEqual(tf.program_contrast, 0)
        edges["mesor"] = [-2, 2]
        np.testing.assert_allclose(programs.extrema(edges).peak_hour, [12, 12])

    def test_grid_and_analytic_classification_remain_distinct(self):
        phi = 11.95 * np.pi / 12
        frame = pd.DataFrame({"mesor": [1], "cosine": [np.cos(phi)], "sine": [np.sin(phi)],
                              "abs_peak_zt_h": [12.]})
        self.assertEqual(programs.extrema(frame).edge_subgroup.iloc[0], "Light dominant")
        self.assertEqual(target_sets.peak_modes(frame.abs_peak_zt_h)[0], "Dark dominant")


class BindingTests(unittest.TestCase):
    def test_unlisted_targets_are_outside_the_denominator(self):
        df = pd.DataFrame({"target": ["One", "Two", "Three"], "public_node": ["ONE", "TWO", None],
                           "Mfold": [2., None, None], "published_peak_pvalue": [.1, None, None]})
        self.assertEqual(klf10.binding_statistics(df, 4, 2)[:2], (2, 1))
        reference = pd.DataFrame({"node name": ["ONE", "Two", "Four"],
                                  "Mfold": [2., 1., 1.], "pval": [.1, None, .5]})
        self.assertEqual(klf10.match_network(df.target, reference), (3, 2, {"one", "two"}, {"one"}))

    def test_atlas_union_and_pv_heatmap_use_different_sets(self):
        atlas = pd.DataFrame({"target": ["both", "pv", "cv", "neither"],
                              "present_PV": [True, True, False, False],
                              "present_CV": [True, False, True, False]})
        self.assertEqual(klf10.atlas_counts(atlas), (4, 3, 2))

    def test_duplicate_atlas_target_rejected(self):
        with self.assertRaisesRegex(ValueError, "one row"):
            klf10.atlas_counts(pd.DataFrame({"target": ["Gene", "GENE"]}))


if __name__ == "__main__":
    unittest.main()
