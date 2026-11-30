import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from chronoregnet.circagrn import export_edges


class ExportInputSecurity(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.parameters = self.root / "parameters.npz"
        self.metadata = self.root / "unit_metadata.json"
        self.metadata.write_text('{"cell_type":"test","condition":"WT"}', encoding="utf-8")
        np.savez(
            self.parameters,
            tf_names=np.array(["TF0", "TF1"]),
            gene_names=np.array(["G0", "G1", "G2"]),
            edge_tf_indices=np.array([0, 1, 0]),
            edge_gene_indices=np.array([1, 2, 2]),
            beta_e0=np.array([0.5, -0.2, 0.7]),
            fourier_cos=np.array([0.2, 0.3, -0.4]),
            fourier_sin=np.array([0.1, -0.1, 0.5]),
            diffusion_variance=np.ones(3),
            tf_scale=np.ones(2),
            tf_gene_indices=np.array([0, 1]),
            degradation=np.ones(3),
        )

    def skeleton(self, name, object_names=False):
        path = self.root / name
        dtype = object if object_names else str
        np.savez(path, tf_names=np.array(["TF0", "TF1"], dtype=dtype),
                 gene_names=np.array(["G0", "G1", "G2"], dtype=dtype))
        return path

    def export(self, skeleton, output, trusted=False):
        arguments = ["chronoregnet-export", "--parameters", str(self.parameters),
                     "--skeleton", str(skeleton), "--unit_metadata", str(self.metadata),
                     "--output_dir", str(output)]
        if trusted:
            arguments.append("--trusted-legacy-object-arrays")
        with patch.object(sys, "argv", arguments), \
                patch.object(export_edges, "build_reporter", return_value=Mock()):
            export_edges.main()

    def test_unicode_names_use_safe_default(self):
        skeleton = self.skeleton("unicode.npz")
        output = self.root / "unicode_output"
        self.export(skeleton, output)
        record = json.loads((output / "export_meta.json").read_text(encoding="utf-8"))
        self.assertFalse(record["trusted_legacy_object_arrays"])
        self.assertFalse(record["object_name_axes_loaded"])
        self.assertEqual(record["input_sha256"]["skeleton"],
                         hashlib.sha256(skeleton.read_bytes()).hexdigest())
        self.assertEqual(record["input_sha256"]["unit_metadata"],
                         hashlib.sha256(self.metadata.read_bytes()).hexdigest())
        self.assertEqual(record["n_candidate"], 3)
        self.assertTrue((output / "continuous_edges_all_candidates.csv").is_file())

    def test_object_names_are_rejected_by_default(self):
        skeleton = self.skeleton("object.npz", object_names=True)
        output = self.root / "rejected_output"
        with self.assertRaisesRegex(ValueError, "--trusted-legacy-object-arrays"):
            self.export(skeleton, output)
        self.assertFalse((output / "continuous_edges_all_candidates.csv").exists())

    def test_explicit_legacy_mode_preserves_numeric_and_edge_outputs(self):
        unicode_skeleton = self.skeleton("unicode.npz")
        object_skeleton = self.skeleton("object.npz", object_names=True)
        baseline = self.root / "baseline"
        legacy = self.root / "legacy"
        self.export(unicode_skeleton, baseline)
        self.export(object_skeleton, legacy, trusted=True)
        for source in baseline.glob("*.csv"):
            self.assertEqual(source.read_bytes(), (legacy / source.name).read_bytes(), source.name)
        with np.load(baseline / "continuous_edge_functions.npz", allow_pickle=False) as a, \
                np.load(legacy / "continuous_edge_functions.npz", allow_pickle=False) as b:
            self.assertEqual(a.files, b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        record = json.loads((legacy / "export_meta.json").read_text(encoding="utf-8"))
        self.assertTrue(record["trusted_legacy_object_arrays"])
        self.assertTrue(record["object_name_axes_loaded"])
        self.assertEqual(record["input_sha256"]["parameters"],
                         hashlib.sha256(self.parameters.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
