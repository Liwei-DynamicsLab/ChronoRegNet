"""Run eight ALL_CT CircaGRN resource-scaling tasks with resumable profiling."""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
from profile_resources import run_profiled_command, nvidia_snapshot
FORMAL_EPOCHS = 500
SMOKE_EPOCHS = 1

class CampaignError(RuntimeError):
    pass

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def file_record(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'size_bytes': path.stat().st_size, 'sha256': sha256(path)}

def write_json(path, value):
    with Path(path).open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def registry_rows(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 8 or len({r['run_id'] for r in rows}) != 8:
        raise CampaignError('registry must contain eight unique tasks')
    expected = {('cell_count', cells, 2000, 2026) for cells in (500, 1000, 5000, 10000)}
    expected.update(('gene_count', 2000, genes, 2026) for genes in (500, 1000, 5000, 10000))
    actual = set()
    for row in rows:
        try:
            cells, genes, seed = (int(row[key]) for key in ('cells_total', 'genes', 'seed'))
        except (KeyError, ValueError) as error:
            raise CampaignError('registry has invalid scale or seed fields') from error
        if row['run_id'] != f'circagrn_ALL_CT_n{cells}_g{genes}_s{seed}':
            raise CampaignError('registry run ID does not match its scale and seed')
        actual.add((row['sweep'], cells, genes, seed))
    if actual != expected:
        raise CampaignError('registry differs from the frozen eight-task design')
    return rows


def verify_record(path, record):
    path = Path(path)
    size = record.get('size_bytes', record.get('bytes'))
    if not path.is_file() or path.stat().st_size != size or sha256(path) != record.get('sha256'):
        raise CampaignError(f'registered input content changed: {path}')


def verify_prepared(base, prepared):
    manifest = read_json(prepared / 'prepared_inputs_manifest.json')
    if manifest.get('technical_status') != 'PASS':
        raise CampaignError('prepared inputs have not passed their technical checks')
    for name, record in manifest['input_hashes'].items():
        verify_record(base / name, record)
    for level, record in manifest['cell_axes'].items():
        verify_record(prepared / 'cell_axes' / f'ALL_CT_n{level}.npy', record)
    for level, record in manifest['gene_axes'].items():
        axis_root = prepared / 'gene_axes' / f'g{level}'
        if read_json(axis_root / 'axis_manifest.json') != record:
            raise CampaignError(f'gene axis metadata changed: g{level}')
        for key, filename in (('gene_indices', 'gene_indices.npy'), ('gene_names', 'gene_names.npy'),
                              ('skeleton', 'skeleton_integrated.npz')):
            verify_record(axis_root / filename, record[key])


def verify_runtime(runner, identity):
    runtime_root = runner.parent.parent
    if runner != runtime_root / 'stage2/run_stage2.py':
        raise CampaignError('stage2_runner must be the registered stage2/run_stage2.py')
    for relative, record in identity['files'].items():
        verify_record(runtime_root / relative, record)

def next_attempt(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name.split('_')[-1]) for p in root.glob('attempt_*') if p.name.split('_')[-1].isdigit()]
    return root / f'attempt_{(max(nums) if nums else 0) + 1:02d}'

def task_pass(path):
    try:
        return Path(path).is_file() and read_json(path).get('technical_status') == 'PASS'
    except Exception:
        return False

def prepare_task_inputs(base, prepared, row, task_root):
    root = task_root / 'input_cache'
    manifest_path = root / 'input_manifest.json'
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if (manifest.get('run_id') != row['run_id'] or manifest.get('cells') != int(row['cells_total'])
                or manifest.get('genes') != int(row['genes'])):
            raise CampaignError('cached task input belongs to a different registry row')
        for rec in manifest['files'].values():
            verify_record(root / Path(rec['path']).name, rec)
        verify_record(prepared / 'cell_axes' / f"ALL_CT_n{row['cells_total']}.npy", manifest['cell_indices'])
        verify_record(prepared / 'gene_axes' / f"g{row['genes']}" / 'gene_indices.npy', manifest['gene_indices'])
        return (root, manifest)
    if root.exists():
        raise CampaignError(f'partial input cache lacks manifest: {root}')
    root.mkdir(parents=True)
    cells = int(row['cells_total'])
    genes = int(row['genes'])
    cell_idx = np.load(prepared / 'cell_axes' / f'ALL_CT_n{cells}.npy').astype(np.int64)
    gene_idx = np.load(prepared / 'gene_axes' / f'g{genes}' / 'gene_indices.npy').astype(np.int64)
    expr = np.load(base / 'expr_final.npy', mmap_mode='r')
    np.save(root / 'expr_final.npy', np.asarray(expr[np.ix_(cell_idx, gene_idx)], dtype=np.float32))
    for name, pickle in {'phase.npy': False, 'phase_kappa.npy': False, 'log_library_size.npy': False, 'batch.npy': True, 'condition.npy': True}.items():
        values = np.load(base / name, allow_pickle=pickle).reshape(-1)
        np.save(root / name, values[cell_idx])
    original = np.load(base / 'cell_type.npy', allow_pickle=True).reshape(-1)[cell_idx]
    np.save(root / 'original_cell_type.npy', original)
    np.save(root / 'cell_type.npy', np.full(cells, 'ALL_CT', dtype='<U6'))
    shutil.copyfile(prepared / 'gene_axes' / f'g{genes}' / 'gene_names.npy', root / 'gene_names.npy')
    files = {p.name: file_record(p) for p in sorted(root.glob('*.npy'))}
    manifest = {'schema_version': '1.0', 'artifact': 'circagrn_crossct_resource_task_input', 'technical_status': 'PASS', 'run_id': row['run_id'], 'cells': cells, 'genes': genes, 'cell_indices': file_record(prepared / 'cell_axes' / f'ALL_CT_n{cells}.npy'), 'gene_indices': file_record(prepared / 'gene_axes' / f'g{genes}' / 'gene_indices.npy'), 'files': files, 'created_at_utc': utc_now(), 'gt_read': False}
    write_json(manifest_path, manifest)
    return (root, manifest)

def command(args, input_root, skeleton, stage2_root, row, epochs, resume):
    cmd = [str(args.gpu_python), '-u', str(args.stage2_runner), '--rna_expression', str(input_root / 'expr_final.npy'), '--gene_names', str(input_root / 'gene_names.npy'), '--phase', str(input_root / 'phase.npy'), '--phase_kappa', str(input_root / 'phase_kappa.npy'), '--cell_type', str(input_root / 'cell_type.npy'), '--log_library_size', str(input_root / 'log_library_size.npy'), '--batch', str(input_root / 'batch.npy'), '--condition', str(input_root / 'condition.npy'), '--skeleton', str(skeleton), '--output_root', str(stage2_root), '--phase_unit', 'radians', '--jitter_sigma', '0.1', '--candidate_prior', 'A_kg_raw', '--candidate_top_k', '20', '--ridge_lambda', '0.0', '--group_lambda', '10.0', '--n_forward', '3', '--min_phase_gap', '0.2617993877991494', '--max_phase_gap', '0.5235987755982988', '--phase_kernel', '10.0', '--pca_components', '16', '--pca_max_features', '512', '--ot_anchors', '24', '--ot_epsilon', '0.1', '--ot_tolerance', '1e-6', '--ot_max_iter', '5000', '--ot_empty_source_policy', 'skip_record', '--variance_floor', '1e-6', '--epochs', str(epochs), '--lr', '0.001', '--batch_size', '256', '--gene_chunk_size', '16', '--seed', row['seed'], '--device', 'cuda', '--checkpoint_interval', '1', '--log_interval', '1', '--console-detail', 'progress', '--only_cell_type', 'ALL_CT']
    if epochs < 500:
        cmd.append('--allow_smoke_epochs')
    if resume:
        cmd.append('--resume')
    return cmd

def find_unit(root, epochs):
    units = sorted((p for p in root.glob('unit_*') if p.is_dir()))
    if len(units) != 1:
        raise CampaignError(f'expected one unit, found {len(units)} under {root}')
    unit = units[0]
    for rel in ('module_b/model_meta.json', 'module_b/sde_parameters.npz', 'module_b/training_log.jsonl'):
        if not (unit / rel).is_file():
            raise CampaignError(f'incomplete unit: {unit / rel}')
    meta = read_json(unit / 'module_b' / 'model_meta.json')
    if int(meta.get('completed_epochs', -1)) != epochs:
        raise CampaignError(f"completed_epochs mismatch: {meta.get('completed_epochs')} != {epochs}")
    return unit

def render_task(task_root, unit, resource_path, row):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    vis = task_root / 'visualization'
    if vis.exists():
        raise CampaignError(f'refusing to overwrite task visualization: {vis}')
    vis.mkdir()
    training = []
    with (unit / 'module_b' / 'training_log.jsonl').open('r', encoding='utf-8') as f:
        for line in f:
            try:
                x = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(x.get('epoch'), int) and isinstance(x.get('global_transition_nll'), (int, float)):
                training.append((x['epoch'], float(x['global_transition_nll'])))
    if not training:
        raise CampaignError('training log has no epoch NLL')
    if any(not np.isfinite(value) for _, value in training):
        raise CampaignError('training log contains non-finite NLL values')
    resource = read_json(resource_path)
    rss = resource.get('memory', {}).get('peak_process_tree_rss_bytes')
    gpu = resource.get('gpu', {}).get('formal_peak_gpu_memory_mib')
    with (vis / 'source_data.csv').open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['epoch', 'global_transition_nll', 'running_time_hours', 'peak_ram_gib', 'peak_gpu_mib'], lineterminator='\n')
        w.writeheader()
        for e, nll in training:
            w.writerow({'epoch': e, 'global_transition_nll': nll, 'running_time_hours': '', 'peak_ram_gib': '', 'peak_gpu_mib': ''})
        w.writerow({'epoch': '', 'global_transition_nll': '', 'running_time_hours': resource.get('wall_time_seconds', 0) / 3600, 'peak_ram_gib': None if rss is None else rss / 2 ** 30, 'peak_gpu_mib': gpu})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), layout='constrained')
    axs[0].plot([x[0] for x in training], [x[1] for x in training], color='#385581')
    axs[0].set(xlabel='Epoch', ylabel='Transition NLL', title='Endpoint trajectory')
    vals = [resource['wall_time_seconds'] / 3600, None if rss is None else rss / 2 ** 30]
    labels = ['Running time\n(h)', 'Peak RAM\n(GiB)']
    for index, (value, color) in enumerate(zip(vals, ['#385581', '#6EB17E'])):
        if value is None:
            axs[1].text(index, 0, 'NA', ha='center', va='bottom', color='0.4')
        else:
            axs[1].bar(index, value, color=color)
    axs[1].set_xticks(range(2), labels)
    axs[1].set_title('Recorded resources')
    for ax in axs:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f"ALL_CT · {int(row['cells_total']):,} cells · {int(row['genes']):,} genes")
    fig.savefig(vis / 'checkpoint_figure.svg', facecolor='white')
    fig.savefig(vis / 'checkpoint_figure.png', dpi=300, facecolor='white')
    plt.close(fig)
    write_json(vis / 'figure_manifest.json', {'schema_version': '1.0', 'stage': 'cross-CT resource-scaling task', 'scientific_claim': 'The registered ALL_CT endpoint completed and its training trajectory and resources were recorded.', 'decision_supported': 'PASS permits inclusion in the resource summary; no GT performance claim is made.', 'technical_status': 'PASS', 'input_hashes': {'model_meta': file_record(unit / 'module_b' / 'model_meta.json'), 'resource': file_record(resource_path)}, 'parameters': {'run_id': row['run_id'], 'seed': int(row['seed'])}, 'source_data': 'source_data.csv', 'outputs': ['checkpoint_figure.svg', 'checkpoint_figure.png'], 'image_model_used': False})
    write_json(vis / 'visual_qa_report.json', {'technical_status': 'PASS', 'manual_review_status': 'PENDING', 'white_background': True, 'png_dpi': 300, 'editable_svg': True})
    (vis / 'decision.md').write_text('# Decision\n\n**TECHNICAL PASS; VISUAL REVIEW PENDING — registered ALL_CT endpoint and resource profile completed.**\n', encoding='utf-8')

def run_one(args, row, task_root, epochs):
    input_root, input_manifest = prepare_task_inputs(args.base_input, args.prepared, row, task_root)
    genes = int(row['genes'])
    skeleton = args.prepared / 'gene_axes' / f'g{genes}' / 'skeleton_integrated.npz'
    stage2 = task_root / 'stage2'
    resume = stage2.exists() and any(stage2.glob('unit_*/module_b/latest.pt'))
    if resume:
        raise CampaignError('Interrupted model fits need a fresh campaign output for comparable end-to-end timing; partial-attempt timings cannot be accepted')
    attempt = next_attempt(task_root / 'resource_attempts')
    result = run_profiled_command(command=command(args, input_root, skeleton, stage2, row, epochs, resume), output=attempt, sample_interval_seconds=1.0, exclusive_gpu=args.exclusive_gpu, tee_output=True)
    if result.get('technical_status') != 'PASS':
        raise CampaignError(f"{row['run_id']} failed; evidence={attempt}")
    unit = find_unit(stage2, epochs)
    resource = attempt / 'resource_profile.json'
    render_task(task_root, unit, resource, row)
    axis = read_json(args.prepared / 'gene_axes' / f'g{genes}' / 'axis_manifest.json')
    record = {'schema_version': '1.0', 'artifact': 'circagrn_crossct_resource_training_task', 'technical_status': 'PASS', 'run_id': row['run_id'], 'sweep': row['sweep'], 'cells': int(row['cells_total']), 'genes': genes, 'seed': int(row['seed']), 'epochs': epochs, 'model_unit': str(unit.resolve()), 'resource_profile': str(resource.resolve()), 'resource_identity': file_record(resource), 'input_manifest': file_record(input_root / 'input_manifest.json'), 'skeleton': file_record(skeleton), 'retained_tfs': axis['retained_tfs'], 'candidate_edges_before_top_k': axis['candidate_edges_before_top_k'], 'candidate_edges_after_top_k': axis['candidate_edges_after_top_k'], 'completed_at_utc': utc_now()}
    write_json(task_root / 'task_manifest.json', record)
    return record

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('project_root', 'gpu_python', 'stage2_runner', 'base_input', 'prepared', 'registry', 'output'):
        p.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    p.add_argument('--mode', choices=('smoke', 'primary'), required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--exclusive-gpu', action='store_true', help='Declare that the GPU is reserved and otherwise idle; permits device-delta memory fallback')
    a = p.parse_args()
    for name in ('project_root', 'gpu_python', 'stage2_runner', 'base_input', 'prepared', 'registry', 'output'):
        setattr(a, name, getattr(a, name).resolve())
    for x in (a.gpu_python, a.stage2_runner, a.registry, a.prepared / 'prepared_inputs_manifest.json'):
        if not x.is_file():
            raise CampaignError(f'missing required file: {x}')
    identity = read_json(Path(__file__).with_name('runtime_identity.json'))
    verify_runtime(a.stage2_runner, identity)
    verify_prepared(a.base_input, a.prepared)
    if nvidia_snapshot(set()).get('device_used_mib') is None:
        raise CampaignError('GPU measurements require a working nvidia-smi device query before training')
    visual = read_json(a.prepared / 'visualization' / 'visual_qa_report.json')
    if visual.get('manual_review_status') != 'PASS':
        raise CampaignError('Inspect the prepared input figure and record manual_review_status=PASS before training')
    rows = registry_rows(a.registry)
    selected = [rows[0]] if a.mode == 'smoke' else rows
    epochs = SMOKE_EPOCHS if a.mode == 'smoke' else FORMAL_EPOCHS
    hashes = {'registry': file_record(a.registry), 'prepared': file_record(a.prepared / 'prepared_inputs_manifest.json'), 'stage2_runner': file_record(a.stage2_runner), 'runner': file_record(Path(__file__)), 'profiler': file_record(Path(__file__).with_name('profile_resources.py'))}
    manifest_path = a.output / 'campaign_manifest.json'
    if a.output.exists():
        if not a.resume:
            raise CampaignError(f'output exists; use --resume for same campaign: {a.output}')
        manifest = read_json(manifest_path)
        if (manifest.get('input_hashes') != hashes or manifest.get('mode') != a.mode
                or manifest.get('exclusive_gpu') != a.exclusive_gpu):
            raise CampaignError('resume refused because frozen inputs changed')
        manifest['technical_status'] = 'RUNNING'
        manifest['resumed_at_utc'] = utc_now()
    else:
        a.output.mkdir(parents=True)
        manifest = {'schema_version': '1.0', 'artifact': 'circagrn_crossct_resource_campaign', 'technical_status': 'RUNNING', 'mode': a.mode, 'exclusive_gpu': a.exclusive_gpu, 'seed': 2026, 'epochs': epochs, 'selected_run_ids': [r['run_id'] for r in selected], 'input_hashes': hashes, 'completed_tasks': [], 'started_at_utc': utc_now()}
    write_json(manifest_path, manifest)
    try:
        for i, row in enumerate(selected, 1):
            task = a.output / 'runs' / row['run_id']
            tm = task / 'task_manifest.json'
            if a.resume and task_pass(tm):
                print(f"[task {i}/{len(selected)}] reuse PASS {row['run_id']}", flush=True)
                saved_tasks = [item for item in manifest['completed_tasks'] if item['run_id'] == row['run_id']]
                if len(saved_tasks) != 1:
                    raise CampaignError('completed task is not uniquely registered in campaign')
                verify_record(tm, saved_tasks[0]['task_manifest'])
                rec = read_json(tm)
                verify_record(Path(rec['resource_profile']), rec['resource_identity'])
                if rec.get('epochs') != epochs:
                    raise CampaignError('completed task endpoint differs from campaign')
            else:
                print(f"[task {i}/{len(selected)}] start {row['run_id']}", flush=True)
                rec = run_one(a, row, task, epochs)
                print(f"[task {i}/{len(selected)}] PASS {row['run_id']}", flush=True)
            manifest['completed_tasks'] = [x for x in manifest['completed_tasks'] if x.get('run_id') != row['run_id']]
            manifest['completed_tasks'].append({'run_id': row['run_id'], 'task_manifest': file_record(tm)})
            manifest['updated_at_utc'] = utc_now()
            write_json(manifest_path, manifest)
    except Exception as e:
        manifest.update(technical_status='FAIL', failed_at_utc=utc_now(), error=f'{type(e).__name__}: {e}')
        write_json(manifest_path, manifest)
        raise
    manifest.update(technical_status='PASS', completed_at_utc=utc_now(), n_completed=len(selected))
    write_json(manifest_path, manifest)
    print(json.dumps({'technical_status': 'PASS', 'completed': len(selected), 'output': str(a.output)}, ensure_ascii=False))
    return 0
if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except CampaignError as e:
        print(f'TECHNICAL FAIL: {e}', file=sys.stderr)
        raise SystemExit(2)
