import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chronoregnet.plot.diagnostics import history_figure, main, phase_figure
from chronoregnet.clockvae import config


class DiagnosticPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_loss_gaps_remain_missing(self):
        frame = pd.DataFrame({"epoch": [1, 2, 3], "trn_loss": [3, 2, 1], "val_loss": [4, np.nan, 2]})
        figure = history_figure(frame)
        self.assertTrue(np.isnan(figure.axes[0].lines[1].get_ydata()[1]))
        with self.assertRaises(ValueError):
            history_figure(frame.iloc[[1, 0, 2]])

    def test_phase_wrap_and_range_are_explicit(self):
        frame = pd.DataFrame({"predicted_phase_h": [23., 1.], "reference_phase_h": [1., 23.]})
        figure = phase_figure(frame)
        bars = figure.axes[1].patches
        self.assertEqual(sum(bar.get_height() for bar in bars), 2)
        occupied = [bar.get_x() for bar in bars if bar.get_height()]
        self.assertEqual(occupied, [-2., 2.])
        frame.loc[0, "predicted_phase_h"] = 24.
        with self.assertRaises(ValueError):
            phase_figure(frame)

    def test_bundle_records_source_and_requires_visual_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "pairs.csv"
            source.write_bytes(b"predicted_phase_h,reference_phase_h\n1,2\n3,4\n")
            output = root / "plots"
            self.assertEqual(main(["phase", "--input", str(source), "--output-dir", str(output)]), 0)
            self.assertEqual((output / "source_data.csv").read_bytes(), source.read_bytes())
            for filename in ("checkpoint_figure.png", "checkpoint_figure.svg", "decision.md"):
                self.assertGreater((output / filename).stat().st_size, 0)
            manifest = json.loads((output / "figure_manifest.json").read_text())
            self.assertEqual(manifest["input"]["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(manifest["decision"], "REVIEW_REQUIRED")
            with self.assertRaises(FileExistsError):
                main(["phase", "--input", str(source), "--output-dir", str(output)])

    def test_palette_matches_clockvae(self):
        path = Path(config.__file__).resolve().parents[1] / "_execution/palette.json"
        palette = json.loads(path.read_text())
        self.assertEqual(palette["palette"], config.PALETTE)
