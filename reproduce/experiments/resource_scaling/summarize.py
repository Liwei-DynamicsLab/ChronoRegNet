"""Finalize the eight-task ALL_CT resource-scaling campaign."""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from run_campaign import registry_rows as frozen_registry, verify_record

class FinalizationError(RuntimeError):
    pass

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha256(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def file_record(p):
    p = Path(p)
    return {'path': str(p.resolve()), 'size_bytes': p.stat().st_size, 'sha256': sha256(p)}

def write_json(p, v):
    with Path(p).open('w', encoding='utf-8') as f:
        json.dump(v, f, ensure_ascii=False, indent=2)
        f.write('\n')

def registry_rows(p):
    return frozen_registry(p)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--training', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.registry = a.registry.resolve()
    a.training = a.training.resolve()
    a.output = a.output.resolve()
    if a.output.exists():
        raise FinalizationError(f'refusing to overwrite: {a.output}')
    campaign = read_json(a.training / 'campaign_manifest.json')
    if (campaign.get('technical_status') != 'PASS' or campaign.get('n_completed') != 8
            or campaign.get('mode') != 'primary' or campaign.get('epochs') != 500):
        raise FinalizationError('training campaign is not a complete 8-task PASS')
    verify_record(a.registry, campaign['input_hashes']['registry'])
    rows = []
    for reg in registry_rows(a.registry):
        tm = a.training / 'runs' / reg['run_id'] / 'task_manifest.json'
        if not tm.is_file():
            raise FinalizationError(f'missing task manifest: {tm}')
        task = read_json(tm)
        registered = [item for item in campaign['completed_tasks'] if item['run_id'] == reg['run_id']]
        if len(registered) != 1:
            raise FinalizationError('task is not uniquely registered in campaign')
        verify_record(tm, registered[0]['task_manifest'])
        if (task.get('technical_status') != 'PASS' or task.get('epochs') != 500
                or task.get('run_id') != reg['run_id'] or task.get('seed') != int(reg['seed'])
                or task.get('cells') != int(reg['cells_total']) or task.get('genes') != int(reg['genes'])):
            raise FinalizationError(f"non-PASS task: {reg['run_id']}")
        visual = read_json(tm.parent / 'visualization/visual_qa_report.json')
        if visual.get('manual_review_status') != 'PASS':
            raise FinalizationError(f"task visual review is pending: {reg['run_id']}")
        verify_record(Path(task['resource_profile']), task['resource_identity'])
        resource = read_json(Path(task['resource_profile']))
        wall = resource.get('wall_time_seconds')
        if (resource.get('technical_status') != 'PASS' or resource.get('target_exit_code') != 0
                or not isinstance(wall, (int, float)) or not np.isfinite(wall) or wall <= 0):
            raise FinalizationError(f"invalid resource profile: {reg['run_id']}")
        memory = resource.get('memory', {})
        gpu = resource.get('gpu', {})
        rss = memory.get('peak_process_tree_rss_bytes')
        rows.append({'run_id': reg['run_id'], 'sweep': reg['sweep'], 'cells': int(reg['cells_total']), 'genes': int(reg['genes']), 'seed': int(reg['seed']), 'running_time_hours': resource.get('wall_time_seconds') / 3600, 'peak_process_tree_ram_gib': None if rss is None else rss / 2 ** 30, 'peak_gpu_memory_mib': gpu.get('formal_peak_gpu_memory_mib'), 'gpu_measurement_basis': gpu.get('formal_measurement_basis'), 'retained_tfs': task['retained_tfs'], 'candidate_edges_before_top_k': task['candidate_edges_before_top_k'], 'candidate_edges_after_top_k': task['candidate_edges_after_top_k'], 'technical_failure': 0, 'task_manifest_sha256': sha256(tm), 'resource_profile_sha256': sha256(Path(task['resource_profile']))})
    a.output.mkdir(parents=True)
    vis = a.output / 'visualization'
    vis.mkdir()
    fields = list(rows[0])
    for name in ('resource_scaling_source_data.csv',):
        with (a.output / name).open('x', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    with (vis / 'source_data.csv').open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'], 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    specs = [('running_time_hours', 'Running time (h)'), ('peak_process_tree_ram_gib', 'Peak process-tree RAM (GiB)'), ('peak_gpu_memory_mib', 'Peak GPU memory (MiB)'), ('candidate_edges_after_top_k', 'Candidate edges after Top20')]
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 9.3), layout='constrained')
    colors = {'cell_count': '#385581', 'gene_count': '#E79732'}
    for col, sweep in enumerate(('cell_count', 'gene_count')):
        subset = [r for r in rows if r['sweep'] == sweep]
        xfield = 'cells' if sweep == 'cell_count' else 'genes'
        subset.sort(key=lambda r: r[xfield])
        x = np.arange(len(subset))
        labels = [f'{r[xfield]:,}' for r in subset]
        for ri, (metric, ylabel) in enumerate(specs):
            ax = axes[ri, col]
            vals = [r[metric] for r in subset]
            valid = np.asarray([v is not None for v in vals])
            numeric = np.asarray([np.nan if v is None else float(v) for v in vals])
            ax.bar(x[valid], numeric[valid], width=0.68, color=colors[sweep], alpha=0.3, edgecolor=colors[sweep], linewidth=0.8)
            ax.plot(x[valid], numeric[valid], marker='o', color=colors[sweep], linewidth=1.4)
            for xi, v in zip(x, numeric):
                if np.isfinite(v):
                    ax.text(xi, v, f'{v:.2f}' if v < 100 else f'{v:,.0f}', ha='center', va='bottom', fontsize=6)
                else:
                    ax.text(xi, 0, 'NA', ha='center', va='bottom', fontsize=6, color='#666666')
            ax.set_xticks(x, labels)
            ax.set_xlabel('Total cells' if sweep == 'cell_count' else 'Genes')
            ax.set_ylabel(ylabel)
            ax.set_ylim(bottom=0)
            ax.set_title(('Cell-count sweep' if sweep == 'cell_count' else 'Gene-count sweep') + f' · {ylabel}')
    fig.suptitle('CircaGRN cross-cell-type resource scaling', fontsize=11, fontweight='bold')
    for ext, kwargs in [('svg', {}), ('pdf', {}), ('png', {'dpi': 300}), ('tiff', {'dpi': 600})]:
        fig.savefig(vis / f'checkpoint_figure.{ext}', facecolor='white', bbox_inches='tight', **kwargs)
    plt.close(fig)
    manifest = {'schema_version': '1.0', 'artifact': 'circagrn_crossct_resource_scaling_summary', 'technical_status': 'PASS', 'manual_review_status': 'PENDING', 'completed_at_utc': utc_now(), 'scientific_claim': 'CircaGRN compute resources were measured across prespecified cross-CT cell and gene scales without CT-specific comparison.', 'decision_supported': 'Technical completeness; manual final-size review remains required.', 'registered_tasks': 8, 'seed': 2026, 'input_hashes': {'registry': file_record(a.registry), 'training_campaign': file_record(a.training / 'campaign_manifest.json')}, 'plotting_code': file_record(Path(__file__)), 'source_data': 'source_data.csv', 'outputs': ['checkpoint_figure.svg', 'checkpoint_figure.pdf', 'checkpoint_figure.png', 'checkpoint_figure.tiff'], 'limitations': ['one prespecified seed', 'gene-count sweep changes retained TF and candidate-edge counts', 'no GT performance claim']}
    write_json(a.output / 'summary_manifest.json', manifest)
    write_json(vis / 'figure_manifest.json', manifest)
    write_json(vis / 'visual_qa_report.json', {'technical_status': 'PASS', 'manual_review_status': 'PENDING', 'white_background': True, 'png_dpi': 300, 'tiff_dpi': 600, 'editable_svg': True, 'editable_pdf': True, 'source_data_retained': True, 'axes_start_at_zero': True, 'uncertainty_not_shown': 'one deterministic task per scale'})
    (vis / 'decision.md').write_text('# Decision\n\n**TECHNICAL PASS; MANUAL SCIENTIFIC REVIEW PENDING.**\n\nAll eight registered ALL_CT resource tasks completed. No GT performance claim is made.\n', encoding='utf-8')
    print(json.dumps({'technical_status': 'PASS', 'tasks': 8, 'output': str(a.output)}, ensure_ascii=False))
    return 0
if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except FinalizationError as e:
        print(f'TECHNICAL FAIL: {e}', file=sys.stderr)
        raise SystemExit(2)
