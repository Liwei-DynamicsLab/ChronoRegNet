import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

from chronoregnet.skeleton.builder import top_k_per_target
from chronoregnet.skeleton.config import load_config
from chronoregnet.skeleton.util import validate_nonnegative


def valid_config():
    return {'schema_version': '1.0', 'run_id': 'example', 'output_dir': 'output',
            'axes': {'peaks_csv': 'peaks.csv', 'gene_names': 'genes.txt',
                     'peak_gene_map': 'map.npz'},
            'cohort': {'h5ad': 'cells.h5ad', 'raw_h5': 'counts.h5',
                       'metadata_csv': 'metadata.csv'},
            'prior': {'provider': 'tf_gene_matrix'},
            'candidate': {'accessibility_mode': 'support_only', 'top_k_per_target': 20},
            'tf_catalog': {'path': 'tf.txt'}, 'palette': 'palette.json'}


class ConfigGuards(unittest.TestCase):
    def load(self, payload):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(payload), encoding='utf-8')
            result = load_config(path)
            self.assertEqual(result.output_dir, (Path(directory) / 'output').resolve())
            return result

    def test_valid_defaults_are_preserved(self):
        payload = valid_config()
        result = self.load(payload)
        self.assertEqual(result.raw, payload)
        self.assertEqual(result.run_id, 'example')

    def test_top_k_rejects_coercions(self):
        for value in (20.9, True, '20', None, 0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                payload = valid_config()
                payload['candidate']['top_k_per_target'] = value
                self.load(payload)

    def test_root_and_sections_require_objects(self):
        for payload in ([], None, 2):
            with self.subTest(root=payload), self.assertRaises(ValueError):
                self.load(payload)
        for key in ('axes', 'cohort', 'prior', 'candidate', 'tf_catalog'):
            with self.subTest(section=key), self.assertRaises(ValueError):
                payload = valid_config()
                payload[key] = []
                self.load(payload)

    def test_run_id_requires_nonempty_string(self):
        for value in (None, True, 4, '', '  '):
            with self.subTest(value=value), self.assertRaises(ValueError):
                payload = valid_config()
                payload['run_id'] = value
                self.load(payload)

    def test_paths_reject_null_and_empty(self):
        for value in (None, '', ' ', False, 2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                payload = valid_config()
                payload['axes']['gene_names'] = value
                self.load(payload)

    def test_self_loops_require_literal_false(self):
        for value in (True, 0, '', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                payload = valid_config()
                payload['candidate']['allow_self_loops'] = value
                self.load(payload)


class SparseGuards(unittest.TestCase):
    def test_negative_duplicate_cannot_cancel(self):
        matrix = sp.coo_matrix(([2., -1.], ([0, 0], [0, 0])), shape=(1, 1))
        with self.assertRaises(ValueError):
            validate_nonnegative(matrix, 'prior')

    def test_complex_and_nonfinite_are_rejected(self):
        for value in (complex(1, 1), np.nan, np.inf, 1e40):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_nonnegative(sp.csr_matrix([[value]]), 'prior')

    def test_positive_duplicates_sum_without_mutation(self):
        matrix = sp.csr_matrix((np.array([2., 1., 0.], dtype=np.float32),
                               np.array([0, 0, 1]), np.array([0, 3])), shape=(1, 2))
        before = copy.deepcopy(matrix)
        result = validate_nonnegative(matrix, 'prior')
        np.testing.assert_array_equal(result.toarray(), [[3., 0.]])
        for name in ('data', 'indices', 'indptr'):
            np.testing.assert_array_equal(getattr(matrix, name), getattr(before, name))

    def test_positive_overflow_after_coalescing_is_rejected(self):
        matrix = sp.coo_matrix(([3e38, 3e38], ([0, 0], [0, 0])), shape=(1, 1))
        with self.assertRaises(ValueError):
            validate_nonnegative(matrix, 'prior')

    def test_top_k_support_mismatch_is_rejected(self):
        mask = sp.csr_matrix([[1, 0], [0, 1]])
        prior = sp.csr_matrix([[0, 1], [1, 0]])
        with self.assertRaises(ValueError):
            top_k_per_target(mask, prior, 1)

    def test_top_k_rejects_noninteger_and_preserves_ties(self):
        mask = sp.csr_matrix(np.ones((3, 2)))
        for value in (True, 1.2, '1', 0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                top_k_per_target(mask, mask, value)
        np.testing.assert_array_equal(top_k_per_target(mask, mask, 1).toarray(),
                                      [[1, 1], [0, 0], [0, 0]])


if __name__ == '__main__':
    unittest.main()
