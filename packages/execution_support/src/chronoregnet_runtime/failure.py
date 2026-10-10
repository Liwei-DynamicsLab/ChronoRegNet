"""Render operational failure evidence without inventing scientific results."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import textwrap

from .execution import file_record, new_failure_directory


def record_failure(output, stage, error, *, code):
    output = Path(output)
    destination = new_failure_directory(output)
    visual = destination / 'visualization'
    visual.mkdir()
    records, inputs = [], []
    for name in ('config.json', 'bootstrap_inputs.json', 'RUNNING.json', 'manifest.json'):
        path = output / name
        if path.is_file():
            inputs.append(file_record(path))
    log = output / 'training_log.jsonl'
    if log.is_file():
        inputs.append(file_record(log))
        for line in log.read_text(encoding='utf-8').splitlines():
            try:
                item = json.loads(line)
                epoch, nll = int(item['epoch']), float(item['global_transition_nll'])
                if math.isfinite(nll):
                    records.append(dict(record_type='training', epoch=epoch, global_transition_nll=nll, status='RECORDED'))
            except (ValueError, KeyError, TypeError):
                continue
    records.append(dict(record_type='stage_state', epoch='', global_transition_nll='', status='FAIL'))
    with (visual / 'source_data.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, ('record_type', 'epoch', 'global_transition_nll', 'status'))
        writer.writeheader()
        writer.writerows(records)
    event = dict(status='FAIL', stage=stage, error_type=type(error).__name__, message=str(error),
                 at_utc=datetime.now(timezone.utc).isoformat(), original_output=str(output.resolve()))
    (destination / 'failure.json').write_text(json.dumps(event, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    palette_path = Path(__file__).with_name('palette.json')
    palette = json.loads(palette_path.read_text(encoding='utf-8'))
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 9, 'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(1, 2, figsize=(8, 2.6), layout='constrained')
        axes[0].axis('off')
        axes[0].set_title(stage + ' | FAIL', loc='left', weight='bold')
        message = '\n'.join(textwrap.wrap(str(error)[:230], width=45))
        axes[0].text(0, .86, type(error).__name__ + '\n\n' + message, va='top', transform=axes[0].transAxes)
        training = [row for row in records if row['record_type'] == 'training']
        if training:
            axes[1].plot([r['epoch'] for r in training], [r['global_transition_nll'] for r in training],
                         marker='o', color=palette['palette']['C5'])
            axes[1].set(xlabel='Completed epoch', ylabel='Recorded transition NLL', title='Available numeric record')
            axes[1].spines[['top', 'right']].set_visible(False)
        else:
            axes[1].axis('off')
            axes[1].text(.5, .5, 'No completed training measurements\nNo performance estimate',
                         ha='center', va='center', transform=axes[1].transAxes)
        for suffix in ('png', 'svg'):
            fig.savefig(visual / ('checkpoint_figure.' + suffix), dpi=300, facecolor='white')
        plt.close(fig)
    manifest = dict(schema_version=1, decision='FAIL',
        scientific_claim='Operational failure only; no inference of model performance or convergence.',
        supported_decision='Do not advance this run to a scientific acceptance stage.',
        reference='No numeric gate is specified for operational errors.', inputs=inputs,
        parameters=dict(stage=stage), seeds='See unchanged input/config records when available.',
        execution_code=code, plotting_code=file_record(Path(__file__)),
        palette_version=palette['palette_version'], palette=file_record(palette_path),
        source_data=file_record(visual / 'source_data.csv'),
        exports=[file_record(visual / ('checkpoint_figure.' + ext)) for ext in ('png', 'svg')])
    (visual / 'figure_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (visual / 'visual_qa_report.json').write_text(json.dumps(dict(technical_status='PASS',
        scientific_status='FAIL', manual_review_status='PENDING', fabricated_values=False), indent=2), encoding='utf-8')
    (visual / 'decision.md').write_text('# FAIL\n\nThis attempt failed. Keep the original records; do not advance. '
        'The evidence figure requires attended visual review.\n', encoding='utf-8')
    return destination
