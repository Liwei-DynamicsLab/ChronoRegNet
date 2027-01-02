"""Render benchmark figures from accepted source tables only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import comparison_style as style

METHODS = ('CircaGRN', 'CellOracle', 'Dictys', 'GENIE3', 'LINGER', 'SCODE')
CTS = ('CT1', 'CT2', 'CT3', 'CT4')
DENSITIES = (('0p5pct', .005, '0.5%'), ('1pct', .01, '1%'), ('2pct', .02, '2%'))
FIELDS = ('prediction_precision', 'gt_recall', 'f0_1', 'n_gt_hit_edges_or_edge_timepoints',
          'mean_edge_mae', 'mean_edge_medae', 'mean_edge_rmse')
SHORT = ('precision', 'recall', 'f0_1', 'gt_hits', 'mae', 'medae', 'rmse')
LABELS = ('Precision', 'Recall', r'$F_{0.1}$', 'GT hits', 'MAE', 'MedAE', 'RMSE')
RANK_FIELDS = ('average_precision_selection_score', 'partial_aupr_recall_0_0p3_normalized', 'max_f0_1')
MARKERS = ('o', 's', '^', 'D')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def save(fig, directory, stem):
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(directory / f'{stem}.{extension}', dpi=300, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    return [f'{stem}.{extension}' for extension in ('png', 'pdf', 'svg')]


def require_rows(frame, keys, expected, value_columns):
    if frame.duplicated(list(keys)).any():
        raise ValueError(f'Duplicate records for {keys}')
    actual = set(frame[list(keys)].itertuples(index=False, name=None))
    if actual != set(expected):
        raise ValueError(f'Incomplete or unexpected records for {keys}')
    if not np.isfinite(frame[list(value_columns)].to_numpy(dtype=float)).all():
        raise ValueError(f'Non-finite values in {value_columns}')


def validate_inputs(ep, ranks, pct, curves):
    require_rows(ep, ('method', 'cell_type', 'sparsity'),
                 product(METHODS, CTS, [d[1] for d in DENSITIES]), SHORT)
    require_rows(ranks, ('method', 'cell_type'), product(METHODS, CTS), ('ap', 'paupr', 'max_f0_1'))
    zt = pct.loc[pct.registered_scope == 'zt_resolved']
    require_rows(zt, ('public_method', 'cell_type'), product(METHODS, CTS),
                 [f'{field}_{density}' for density, _, _ in DENSITIES for field in FIELDS])
    if curves.duplicated(['method', 'n_selected']).any() or set(curves.method) != set(METHODS):
        raise ValueError('PR curves require unique selection counts for all six methods')
    values = curves[['recall', 'precision']].to_numpy(dtype=float)
    if not (np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()):
        raise ValueError('PR values must be finite probabilities')
    counts = curves.n_selected.to_numpy(dtype=float)
    if not (np.isfinite(counts).all() and (counts >= 1).all() and (counts <= 7628).all() and (counts == np.floor(counts)).all()):
        raise ValueError('Selection counts must be integers from 1 to 7628')
    for method in METHODS:
        for _, fraction, _ in DENSITIES:
            if not ((curves.method == method) & (curves.n_selected == math.ceil(fraction * 381380))).any():
                raise ValueError(f'Missing PR endpoint: {method}, {fraction}')


def check_circagrn(ep, ranks, zt, curves, full, pr):
    """Check the CT summaries against the individual time points and PR counts."""
    if len(curves) != len(METHODS) * 7628 or curves.groupby('method').n_selected.nunique().ne(7628).any():
        raise ValueError('Expected all 7,628 PR points per method, including each endpoint')
    fields = list(RANK_FIELDS)
    by_zt = full.loc[full.ZT.notna()]
    global_rows = full.loc[full.ZT.isna()]
    require_rows(global_rows, ('cell_type',), product(CTS), fields)
    require_rows(by_zt, ('cell_type', 'ZT'), product(CTS, range(0, 24, 4)), fields)
    if not full.method.eq('CircaGRN').all() or not (
            global_rows.scope.eq('Global').all() and by_zt.scope.eq('ZT-resolved').all()):
        raise ValueError('Unexpected method or scope in CircaGRN ranking table')
    if not full.training_seed.eq(full.cell_type.map(dict(zip(CTS, range(2026, 2030))))).all():
        raise ValueError('Unexpected CT seed')
    def check(a, b):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
    check(global_rows.set_index('cell_type').sort_index()[fields],
          ranks.loc[ranks.method == 'CircaGRN'].set_index('cell_type').sort_index()[['ap', 'paupr', 'max_f0_1']])
    check(by_zt.groupby('cell_type')[fields].mean(),
          zt.loc[zt.public_method == 'CircaGRN'].set_index('cell_type').sort_index()[fields])
    require_rows(pr, ('cell_type', 'n_selected'), product(CTS, range(1, 7629)),
                 ('tp', 'eligible', 'precision', 'recall'))
    check(pr.eligible, pr.cell_type.map(global_rows.set_index('cell_type').n_gt_edges))
    check(pr.tp / pr.n_selected, pr.precision)
    check(pr.tp / pr.eligible, pr.recall)
    macro = curves.loc[curves.method == 'CircaGRN'].set_index('n_selected').sort_index()
    check(macro.index, np.arange(1, 7629))
    fields = ['precision', 'recall']
    check(pr.groupby('n_selected')[fields].mean(), macro[fields])
    for _, fraction, _ in DENSITIES:
        k = math.ceil(381380 * fraction)
        end = pr.loc[pr.n_selected == k].sort_values('cell_type')
        fixed = ep.loc[(ep.method == 'CircaGRN') & (ep.sparsity == fraction)].sort_values('cell_type')
        check(end[fields + ['tp']], fixed[fields + ['gt_hits']])


def aggregate(ep, ranks, zt):
    """Give each CT equal weight after averaging ranking metrics over ZT within CT."""
    rows = []
    for scope, method in product(('global', 'zt_resolved'), METHODS):
        global_scope = scope == 'global'
        times = zt.loc[zt.public_method == method]
        rank_rows = ranks.loc[ranks.method == method] if global_scope else times
        row = dict(public_method=method, registered_scope=scope, n_cell_types=len(CTS))
        for field, short in zip(RANK_FIELDS, ('ap', 'paupr', 'max_f0_1')):
            values = rank_rows[short if global_scope else field]
            row[style._aggregate_field(field, None)] = values.mean()
            if short == 'ap':
                row['population_sd_average_precision_across_ct'] = values.std(ddof=0)
        for density, fraction, _ in DENSITIES:
            global_ct = ep.loc[(ep.method == method) & (ep.sparsity == fraction)]
            for field, short in zip(FIELDS, SHORT):
                values = global_ct[short] if global_scope else times[f'{field}_{density}']
                row[style._aggregate_field(field, density)] = values.sum() if short == 'gt_hits' else values.mean()
                if short == 'gt_hits':
                    unique = values if global_scope else times[f'n_unique_gt_hit_edges_{density}']
                    row[f'n_unique_gt_hit_edges_{density}_sum'] = unique.sum()
                if short == 'mae':
                    row[f'population_sd_mean_edge_mae_{density}_across_ct'] = values.std(ddof=0)
        rows.append(row)
    return pd.DataFrame(rows)


def global_coordinates(ep, curves):
    """Report probabilities and the corresponding percentages used in the paper."""
    for (_, fraction, _), panel in zip(DENSITIES, ('FigureS4d', 'Figure3f', 'FigureS4e')):
        for method in METHODS:
            sub = ep.loc[(ep.method == method) & (ep.sparsity == fraction)].set_index('cell_type')
            for metric in ('precision', 'recall', 'f0_1', 'mae'):
                values = sub[metric].to_dict()
                values['equal_CT_mean'] = sub[metric].mean()
                for ct, raw in values.items():
                    for name in (('Figure3e',) if metric == 'mae' else ('Figure3e', panel)):
                        yield dict(panel=name, method=method, cell_type=ct, metric=metric,
                                   selection_density=fraction, raw_value=raw,
                                   display_value=raw if metric == 'mae' else 100 * raw,
                                   display_unit='original weight unit' if metric == 'mae' else '%')
            segment = curves.loc[(curves.method == method) &
                                 (curves.n_selected <= math.ceil(381380 * fraction))]
            for r in segment.itertuples():
                yield dict(panel=panel + '_curve', method=method, cell_type='equal_CT_mean',
                           metric='precision', selection_density=fraction, raw_value=r.precision,
                           display_value=100 * r.precision, display_unit='%',
                           recall_raw=r.recall, n_selected=r.n_selected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method-order', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--palette', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    required = [args.palette, args.method_order]
    required.extend(args.inputs / name for name in (
        'previous_aggregate.csv', 'zt_per_ct.csv', 'global_per_ct.csv',
        'global_ranking_per_ct.csv', 'global_high_confidence_macro.csv',
        'previous_radar.csv', 'method_colors.json', 'circagrn_full_ranking_per_ct.csv',
        'circagrn_pr_per_ct.csv'))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('Required plot inputs are missing: ' + ', '.join(missing))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data_dir = out / 'source_data'
    data_dir.mkdir()
    inputs = out / 'input_snapshot'
    inputs.mkdir()
    code = out / 'code'
    code.mkdir()
    for name in ('render_comparison.py', 'comparison_style.py'):
        shutil.copy2(Path(__file__).with_name(name), code / name)
    shutil.copy2(args.method_order, inputs / 'method_order.json')
    if tuple(json.loads(args.method_order.read_text(encoding='utf-8'))['methods']) != METHODS:
        raise ValueError('Method order differs from the frozen display contract')
    palette = json.loads(args.palette.read_text(encoding='utf-8'))
    method_palette_path = args.inputs / 'method_colors.json'
    method_palette = json.loads(method_palette_path.read_text(encoding='utf-8'))
    shutil.copy2(method_palette_path, inputs / 'method_colors.json')
    palette_methods = method_palette['methods']
    colors = {m: palette_methods['circaGRN' if m == 'CircaGRN' else m] for m in METHODS}
    inventory = []
    def read(path, target):
        inventory.append(dict(path=path.name, bytes=path.stat().st_size, sha256=sha(path), copied_to=target))
        shutil.copy2(path, inputs / target)
        return pd.read_csv(path)

    old_agg = read(args.inputs / 'previous_aggregate.csv', 'previous_aggregate.csv')
    pct = read(args.inputs / 'zt_per_ct.csv', 'zt_per_ct.csv')
    ep = read(args.inputs / 'global_per_ct.csv', 'global_per_ct.csv')
    ranks = read(args.inputs / 'global_ranking_per_ct.csv', 'global_ranking_per_ct.csv')
    curves = read(args.inputs / 'global_high_confidence_macro.csv', 'global_high_confidence_macro.csv')
    old_radar = read(args.inputs / 'previous_radar.csv', 'previous_radar.csv')
    validate_inputs(ep, ranks, pct, curves)
    full = read(args.inputs / 'circagrn_full_ranking_per_ct.csv', 'circagrn_full_ranking_per_ct.csv')
    pr = read(args.inputs / 'circagrn_pr_per_ct.csv', 'circagrn_pr_per_ct.csv')
    check_circagrn(ep, ranks, pct, curves, full, pr)
    agg = aggregate(ep, ranks, pct)

    comparisons = []
    for _, previous in old_agg.loc[old_agg.public_method != 'CircaGRN'].iterrows():
        method, scope = previous.public_method, previous.registered_scope
        current = agg.loc[(agg.public_method == method) & (agg.registered_scope == scope)].iloc[0]
        for density in [d[0] for d in DENSITIES] + [None]:
            for field in (FIELDS if density else RANK_FIELDS):
                key = style._aggregate_field(field, density)
                np.testing.assert_allclose(previous[key], current[key], rtol=1e-12, atol=1e-14)
                comparisons.append(dict(scope=scope, method=method, density=density or 'threshold_free',
                                        metric=field, previous=previous[key], current=current[key]))
    pd.DataFrame(comparisons).to_csv(data_dir / 'unchanged_method_checks.csv', index=False)

    # Preserve the exact published comparator decimals after checking their CT means.
    baseline = old_agg.loc[old_agg.public_method != 'CircaGRN', agg.columns]
    updated = agg.loc[(agg.public_method == 'CircaGRN') |
                      ((agg.public_method == 'Dictys') & (agg.registered_scope == 'global'))].copy()
    # The original Dictys Global export lacks ancillary SD and unique-hit fields.
    absent = [c for c in updated if c.startswith(('population_sd_', 'n_unique_gt_hit_edges_'))]
    updated.loc[updated.public_method == 'Dictys', absent] = np.nan
    agg = pd.concat([updated, baseline], ignore_index=True)
    agg.to_csv(data_dir / 'aggregate_metrics.csv', index=False)

    per_ct = []
    for scope in ('global', 'zt_resolved'):
        for density, fraction, label in DENSITIES:
            for method in METHODS:
                for ct in CTS:
                    row = dict(scope=scope, method=method, cell_type=ct, density=density, sparsity=fraction)
                    if scope == 'global':
                        source = ep.loc[(ep.method == method) & (ep.cell_type == ct) & (ep.sparsity == fraction)].iloc[0]
                        row.update({field: source[short] for field, short in zip(FIELDS, SHORT)})
                    else:
                        source = pct.loc[(pct.public_method == method) & (pct.cell_type == ct) & (pct.registered_scope == scope)].iloc[0]
                        row.update({field: source[f'{field}_{density}'] for field in FIELDS})
                    per_ct.append(row)
    per_ct = pd.DataFrame(per_ct)
    assert np.isfinite(per_ct[list(FIELDS)].to_numpy()).all()
    per_ct['n_gt_hit_edges_or_edge_timepoints'] = per_ct['n_gt_hit_edges_or_edge_timepoints'].astype(float)
    per_ct.to_csv(data_dir / 'fixed_density_per_ct.csv', index=False)
    records = agg.to_dict('records')
    exports, reference_rows = [], []
    radar_checks = []

    def panel(axis):
        axis.spines[['top', 'right']].set_visible(False)
        axis.yaxis.set_major_locator(MaxNLocator(4))

    def bars(axes, scope, fraction, label, fields):
        subset = per_ct.loc[(per_ct.scope == scope) & (per_ct.sparsity == fraction)]
        for i, (axis, field) in enumerate(zip(axes, fields)):
            for x, method in enumerate(METHODS):
                values = subset.loc[subset.method == method].set_index('cell_type').loc[list(CTS), field]
                axis.bar(x, values.mean(), color=colors[method], width=.68, zorder=2)
                for offset, value, marker in zip(np.linspace(-.15, .15, 4), values, MARKERS):
                    axis.scatter(x + offset, value, marker=marker, s=16, facecolor='white', edgecolor='#30383b', lw=.5, zorder=5)
            reference = subset.loc[subset.method == 'CircaGRN', field].mean()
            axis.axhline(reference, color='#8c8c8c', ls=(0, (4, 3)), lw=.85, zorder=4)
            reference_rows.append(dict(scope=scope, sparsity=fraction, metric=field, reference=reference,
                                       definition='Equal-weight CT mean; not a significance threshold'))
            title = LABELS[FIELDS.index(field)]
            axis.set_title(title + '@' + label, pad=4)
            axis.set_ylim(0, max(float(subset[field].max()) * 1.23, 1e-4))
            axis.set_xticks(range(6), METHODS, rotation=45, ha='right')
            if field != FIELDS[3]:
                axis.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2), useMathText=True)
            panel(axis)

    for scope in ('global', 'zt_resolved'):
        folder = out / 'figures' / scope
        folder.mkdir(parents=True)
        style._style()
        for function, stem in ((style._vertical_all_sparsities_matrix, 'performance_matrix'),
                               (style._split_default_matrix, 'performance_matrix_0p5pct'),
                               (style._sparsity_profiles, 'sparsity_sensitivity'),
                               (style._radar, 'performance_radar')):
            old_stem, files, rows = function(records, scope, colors, folder, data_dir)
            for extension in ('png', 'pdf', 'svg'):
                (folder / f'{old_stem}.{extension}').rename(folder / f'{stem}.{extension}')
            (data_dir / f'{old_stem}.csv').rename(data_dir / f'{scope}_{stem}.csv')
            exports.append(dict(scope=scope, stem=stem, source=f'{scope}_{stem}.csv'))
            if stem == 'performance_radar':
                frame = pd.DataFrame(rows)
                for (density, metric), group in frame.groupby(['density', 'metric']):
                    lower = metric in FIELDS[4:]
                    ordered = group.sort_values('raw_value').display_normalized_performance.to_numpy()
                    assert np.all(np.diff(ordered) <= 1e-12) if lower else np.all(np.diff(ordered) >= -1e-12)
                    radar_checks.append(dict(scope=scope, density=density, metric=metric,
                                             lower_is_better=lower, direction='outward_is_better', status='PASS'))
        plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                             'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7})
        for density, fraction, label in DENSITIES:
            if scope == 'global':
                fig = plt.figure(figsize=(8.6, 4.2))
                axis = fig.add_axes([.075, .20, .294, .57])
                axes = [fig.add_axes([.403 + col * .319, .61 if row == 0 else .20, .264, .24]) for row in range(2) for col in range(2)]
                for method in METHODS:
                    data = curves.loc[(curves.method == method) & (curves.n_selected <= math.ceil(fraction * 381380))].sort_values('n_selected')
                    axis.plot(data.recall, data.precision, color=colors[method], lw=1.25)
                    axis.scatter(data.recall.iloc[-1], data.precision.iloc[-1], s=14, color=colors[method], edgecolor='white', lw=.4, zorder=5)
                axis.set(xlabel='Recall', ylabel='Precision', xlim=(0, None), ylim=(0, None))
                axis.ticklabel_format(axis='both', style='sci', scilimits=(-2, -2), useMathText=True)
                panel(axis)
                handles = [Line2D([], [], color=colors[m], label=m, lw=1.5) for m in METHODS]
                axis.legend(handles=[handles[i] for i in (0, 2, 4, 1, 3, 5)], ncol=2,
                            loc='lower left', bbox_to_anchor=(-.03, 1.1), frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=.7)
                axis.text(-.20, 1.08, 'a', transform=axis.transAxes, weight='bold')
                bars(axes, scope, fraction, label, FIELDS[:4])
                for i, ax in enumerate(axes):
                    ax.text(-.17, 1.08, chr(98 + i), transform=ax.transAxes, weight='bold')
                    if i < 2:
                        ax.set_xticklabels([])
                title = 'Global high-confidence edge recovery (top ' + label + ')'
            else:
                fig, axes = plt.subplots(1, 4, figsize=(9.1, 3.0))
                bars(axes, scope, fraction, label, FIELDS[:4])
                fig.subplots_adjust(left=.06, right=.985, top=.79, bottom=.28, wspace=.42)
                title = 'ZT-resolved edge recovery (top ' + label + ')'
            fig.suptitle(title, y=.98, fontsize=11, weight='bold')
            fig.legend(handles=[Line2D([], [], marker=m, color='none', markeredgecolor='#30383b', markerfacecolor='white', label=ct, markersize=3.5) for m, ct in zip(MARKERS, CTS)],
                       loc='upper right', bbox_to_anchor=(.99, .935), frameon=False, ncol=4, handletextpad=.3, columnspacing=.8)
            save(fig, folder, 'edge_recovery_' + density)
            exports.append(dict(scope=scope, stem='edge_recovery_' + density, source='fixed_density_per_ct.csv'))
            fig, axes = plt.subplots(1, 3, figsize=(7.8, 3))
            bars(axes, scope, fraction, label, FIELDS[4:])
            fig.suptitle(('Global' if scope == 'global' else 'ZT-resolved') + ' conditional weight fidelity (top ' + label + ')', y=.99, fontsize=10, weight='bold')
            fig.subplots_adjust(left=.065, right=.985, top=.81, bottom=.30, wspace=.36)
            save(fig, folder, 'weight_fidelity_' + density)
            exports.append(dict(scope=scope, stem='weight_fidelity_' + density, source='fixed_density_per_ct.csv'))

    pd.DataFrame(reference_rows).to_csv(data_dir / 'circagrn_reference_lines.csv', index=False)
    pd.DataFrame(radar_checks).to_csv(data_dir / 'radar_direction_checks.csv', index=False)
    matrices = pd.concat([pd.read_csv(data_dir / f'{scope}_performance_matrix.csv',
                                      float_precision='round_trip')
                          for scope in ('global', 'zt_resolved')])
    # The auxiliary GT-hit column is absent from both manuscript matrices.
    paper = matrices.loc[matrices.metric != 'n_gt_hit_edges_or_edge_timepoints'].rename(columns={
        'registered_scope': 'scope', 'public_method': 'method', 'endpoint_rank': 'rank',
        'display_normalized_performance': 'relative_score'})
    paper[['scope', 'density', 'metric', 'method', 'raw_value', 'higher_is_better',
           'rank', 'relative_score']].to_csv(data_dir / 'plot_matrix.csv', index=False)
    coordinates = pd.DataFrame(global_coordinates(ep, curves))
    coordinates['n_selected'] = coordinates['n_selected'].astype('Int64')
    coordinates.to_csv(data_dir / 'global_panel_coordinates.csv', index=False)
    new_radar = pd.read_csv(data_dir / 'global_performance_radar.csv')
    valid_old = old_radar.dropna(subset=['raw_value'])
    paired = valid_old.merge(new_radar, on=['public_method', 'density', 'metric'], suffixes=('_previous', '_current'))
    assert len(paired) == 105
    unchanged = paired.loc[paired.public_method != 'CircaGRN']
    np.testing.assert_allclose(unchanged.raw_value_previous, unchanged.raw_value_current, rtol=1e-12, atol=1e-14)
    paired.to_csv(data_dir / 'radar_previous_current_comparison.csv', index=False)
    pd.DataFrame(inventory).to_csv(data_dir / 'input_inventory.csv', index=False)
    bundle = out / 'visualization'
    bundle.mkdir()
    for extension in ('png', 'pdf', 'svg'):
        shutil.copy2(out / 'figures/global' / f'performance_matrix.{extension}', bundle / f'checkpoint_figure.{extension}')
    shutil.copy2(data_dir / 'fixed_density_per_ct.csv', bundle / 'source_data.csv')
    write_json(bundle / 'figure_manifest.json', dict(
        status='PENDING_VISUAL_REVIEW', device=sys.platform, scope='Frozen-table rendering only; no evaluation or fitting',
        scientific_claim='Six-method Global and ZT-resolved edge recovery and conditional weight fidelity are shown separately.',
        figures=exports, methods=METHODS, simulation_seed=42, independent_seed_count=1,
        inputs=inventory, palette=dict(path=args.palette.name, sha256=sha(args.palette)),
        method_palette=dict(path=method_palette_path.name, sha256=sha(method_palette_path)),
        implementation='Reviewed comparison_style.py; accepted layout and metric definitions retained',
        matrix='Area encodes min-max benefit; color encodes dense rank. CT-summed GT hits retained as in the original matrix.',
        radar='Per metric and density, lower errors map outward via 1 - (x-min)/(max-min); other metrics map outward via (x-min)/(max-min). Six methods share one scale.',
        bars='Equal-weight CT means and all four CT markers; ZT metrics retain their registered within-CT aggregation.',
        reference='Gray dashed line is the CircaGRN CT mean, not a significance threshold.',
        inference_limits=['Weight errors are conditional on recovered true edges.', 'CTs are not independent simulation replicates.', 'No significance test or composite/radar-area score.'],
        resource_comparison_updated=False, circagrn_seeds=dict(zip(CTS, range(2026, 2030))),
        plotting_code_sha256=sha(Path(__file__)), style_sha256=sha(Path(style.__file__)),
        output_files=[dict(path=path.relative_to(out).as_posix(), bytes=path.stat().st_size, sha256=sha(path)) for path in sorted((out / 'figures').rglob('*')) if path.is_file()]))
    write_json(bundle / 'visual_qa_report.json', dict(technical_status='PASS', manual_review_status='PENDING',
        old_method_metric_checks=len(comparisons), radar_direction_checks=len(radar_checks), comparator_radar_values_checked=len(unchanged),
        reference_lines=len(reference_rows), png_dpi=300, methods=METHODS))
    (bundle / 'decision.md').write_text('# Visual review\n\nNumeric and direction checks pass. Manual review is pending. Only frozen tables were rendered.\n', encoding='utf-8')
    print(json.dumps(dict(status='TECHNICAL_PASS', figure_sets=len(exports), output=str(out))))


if __name__ == '__main__':
    main()
