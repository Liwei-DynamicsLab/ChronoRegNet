import itertools
import unittest

import numpy as np
import pandas as pd

import comparison_style as style
import render_comparison as render


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.ep = pd.DataFrame([
            dict(method=m, cell_type=c, sparsity=d[1], **dict.fromkeys(render.SHORT, 0.2))
            for m, c, d in itertools.product(render.METHODS, render.CTS, render.DENSITIES)
        ])
        self.ranks = pd.DataFrame([
            dict(method=m, cell_type=c, ap=.2, paupr=.2, max_f0_1=.2)
            for m, c in itertools.product(render.METHODS, render.CTS)
        ])
        fields = [f'{f}_{d}' for d, _, _ in render.DENSITIES for f in render.FIELDS]
        self.pct = pd.DataFrame([
            dict(public_method=m, cell_type=c, registered_scope='zt_resolved', **dict.fromkeys(fields, .2))
            for m, c in itertools.product(render.METHODS, render.CTS)
        ])
        self.curves = pd.DataFrame([
            dict(method=m, n_selected=int(np.ceil(d[1] * 381380)), recall=.2, precision=.3)
            for m, d in itertools.product(render.METHODS, render.DENSITIES)
        ])

    def check(self):
        render.validate_inputs(self.ep, self.ranks, self.pct, self.curves)

    def test_complete_grid(self):
        self.check()

    def test_duplicate_ct_not_silently_selected(self):
        self.ep = pd.concat([self.ep, self.ep.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.check()

    def test_missing_ct(self):
        self.ep = self.ep.iloc[1:]
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.check()

    def test_missing_endpoint(self):
        self.curves = self.curves.iloc[1:]
        with self.assertRaisesRegex(ValueError, 'endpoint'):
            self.check()

    def test_unknown_error_rejected(self):
        self.ep.loc[0, 'mae'] = np.nan
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            self.check()

    def test_probability_not_clipped(self):
        self.curves.loc[0, 'precision'] = 1.01
        with self.assertRaisesRegex(ValueError, 'probabilities'):
            self.check()

    def test_error_direction_and_ties(self):
        values = dict(A=2., B=1., C=1.)
        self.assertEqual(style._rank(values, False), dict(A=2, B=1, C=1))
        self.assertEqual(style._benefit(values, False), dict(A=0., B=1., C=1.))
        self.assertEqual(style._benefit(dict(A=1., B=1.), False), dict(A=.5, B=.5))

    def test_duplicate_method_rejected(self):
        records = [dict(public_method=m, registered_scope='global') for m in render.METHODS]
        with self.assertRaises(ValueError):
            style._method_rows(records + records[:1], 'global')


if __name__ == '__main__':
    unittest.main()
