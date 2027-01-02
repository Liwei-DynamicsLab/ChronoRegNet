import itertools
import unittest
from pathlib import Path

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


class ManuscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(__file__).resolve().parent
        cls.source = base.parents[2] / 'figures/benchmarks/grn_inference/source_data'
        def read(name):
            return pd.read_csv(base / 'input_snapshot' / (name + '.csv'))
        cls.ep = read('global_per_ct')
        cls.ranks = read('global_ranking_per_ct')
        cls.zt = read('zt_per_ct')
        cls.curves = read('global_high_confidence_macro')
        cls.full = read('circagrn_full_ranking_per_ct')
        cls.pr = read('circagrn_pr_per_ct')

    def test_global_and_zt(self):
        render.validate_inputs(self.ep, self.ranks, self.zt, self.curves)
        render.check_circagrn(self.ep, self.ranks, self.zt, self.curves, self.full, self.pr)
        ct = self.ep.loc[self.ep.method == 'CircaGRN'].groupby('sparsity').mean(numeric_only=True)
        np.testing.assert_array_equal((100 * ct.precision).round(3), [.551, .524, .456])
        np.testing.assert_array_equal((100 * ct.recall).round(3), [.566, 1.076, 1.870])
        self.assertEqual(round(ct.mae.iloc[0], 3), .134)
        zt = self.zt.loc[self.zt.public_method == 'CircaGRN']
        self.assertEqual(round(zt.mean_edge_mae_0p5pct.mean(), 3), .137)

    def test_no_mixed_versions(self):
        bad = self.pr.copy()
        bad.loc[0, 'tp'] += 1
        with self.assertRaises(AssertionError):
            render.check_circagrn(self.ep, self.ranks, self.zt, self.curves, self.full, bad)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            render.check_circagrn(self.ep, self.ranks, self.zt, self.curves, self.full.iloc[:-1], self.pr)

    def test_paper_scores(self):
        agg = render.aggregate(self.ep, self.ranks, self.zt).set_index(['registered_scope', 'public_method'])
        table = pd.read_csv(self.source / 'plot_matrix.csv')
        keys = ['scope', 'density', 'metric']
        changes = pd.read_csv(self.source / 'score_changes.csv').set_index(keys)
        self.assertEqual(len(table), 252)
        self.assertEqual(len(changes), 42)
        for key, group in table.groupby(keys):
            scope, density, metric = key
            field = style._aggregate_field(metric, None if density == 'threshold_free' else density)
            column = agg.loc[scope, field].reindex(render.METHODS)
            part = group.set_index('method').loc[list(render.METHODS)]
            high = metric not in render.FIELDS[4:]
            np.testing.assert_allclose(column, part.raw_value, rtol=0, atol=1e-12)
            scores = part.raw_value
            self.assertTrue(part.higher_is_better.eq(high).all())
            np.testing.assert_array_equal(scores.rank(method='dense', ascending=not high), part['rank'])
            relative = (scores - scores.min()) / (scores.max() - scores.min())
            np.testing.assert_allclose(relative if high else 1-relative, part.relative_score, atol=1e-12)
            self.assertAlmostEqual(changes.loc[key, 'current'], scores['CircaGRN'], places=12)
            self.assertEqual(changes.loc[key, 'current_rank'], part.loc['CircaGRN', 'rank'])


if __name__ == '__main__':
    unittest.main()
