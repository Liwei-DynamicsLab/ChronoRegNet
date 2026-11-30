"""Prepare nested ALL_CT cell and gene axes for CircaGRN resource scaling."""
from __future__ import annotations
import argparse, csv, hashlib, json, math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
from scipy import sparse
CELL_TYPES = ('CT1', 'CT2', 'CT3', 'CT4')
CELL_LEVELS = (500, 1000, 2000, 5000, 10000)
GENE_LEVELS = (500, 1000, 2000, 5000, 10000)
SEED = 2026
PREFIXES = ('A_kg', 'A_kg_raw', 'tfgb')

class PreparationError(RuntimeError):
    pass

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def file_record(path: Path) -> dict[str, Any]:
    return {'path': str(path.resolve()), 'size_bytes': path.stat().st_size, 'sha256': sha256(path)}

def write_json(path: Path, value: Any):
    with path.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')

def decode(values):
    return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values.reshape(-1)], dtype=str)

def hours_from_phase(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise PreparationError('phase must be a finite, nonempty one-dimensional vector')
    if np.any(values < 0) or np.any(values >= 2 * math.pi):
        raise PreparationError('frozen phase input must be in radians within [0, 2*pi)')
    return values * 24 / (2 * math.pi)

def csr_from_npz(z, prefix):
    return sparse.csr_matrix((z[f'{prefix}_data'], z[f'{prefix}_indices'], z[f'{prefix}_indptr']), shape=tuple((int(x) for x in z[f'{prefix}_shape'])))

def variance_rank(expression, chunk=256):
    total = np.zeros(expression.shape[1], float)
    total2 = np.zeros(expression.shape[1], float)
    seen = 0
    for start in range(0, expression.shape[0], chunk):
        x = np.asarray(expression[start:start + chunk], dtype=float)
        if not np.isfinite(x).all():
            raise PreparationError(f'non-finite expression rows {start}:{start + len(x)}')
        total += x.sum(0)
        total2 += np.einsum('ij,ij->j', x, x)
        seen += len(x)
        print(f'[variance] {seen}/{expression.shape[0]}', flush=True)
    mean = total / expression.shape[0]
    return np.maximum(total2 / expression.shape[0] - mean * mean, 0)

def build_cell_axes(cell_types, hours, output):
    if np.asarray(cell_types).shape != np.asarray(hours).shape:
        raise PreparationError('phase and cell-type axes differ')
    strata = []
    records = []
    for ct_i, ct in enumerate(CELL_TYPES):
        ct_idx = np.flatnonzero(cell_types == ct)
        if len(ct_idx) != 5000:
            raise PreparationError(f'{ct} has {len(ct_idx)} cells; expected 5000')
        bins = np.floor(hours[ct_idx]).astype(int) % 24
        for hour in range(24):
            local = ct_idx[bins == hour]
            if len(local) == 0:
                raise PreparationError(f'empty stratum {ct}/hour{hour}')
            rng = np.random.default_rng(SEED + ct_i * 100 + hour)
            perm = local[rng.permutation(len(local))]
            strata.append((ct, hour, perm))
            records.append({'record_type': 'available_ct_phase', 'level': 20000, 'category': f'{ct}|{hour:02d}', 'value': len(local)})
    mandatory = np.asarray([int(v[2][0]) for v in strata], dtype=np.int64)
    remainder = []
    for ct, hour, perm in strata:
        n = len(perm)
        remainder.extend((((rank + 0.5) / n, ct, hour, int(idx)) for rank, idx in enumerate(perm[1:], start=1)))
    remainder.sort(key=lambda x: (x[0], CELL_TYPES.index(x[1]), x[2], x[3]))
    ordered = np.concatenate([mandatory, np.asarray([x[3] for x in remainder], dtype=np.int64)])
    paths = {}
    previous = set()
    original_ct = cell_types
    hour_bins = np.floor(hours).astype(int) % 24
    for level in CELL_LEVELS:
        selected = np.sort(ordered[:level])
        current = set(selected.tolist())
        if previous and (not previous.issubset(current)):
            raise PreparationError(f'non-nested cell axis n={level}')
        combo = {(str(original_ct[i]), int(hour_bins[i])) for i in selected}
        if len(combo) != 96:
            raise PreparationError(f'n={level} covers {len(combo)}/96 CT-hour strata')
        path = output / f'ALL_CT_n{level}.npy'
        np.save(path, selected)
        paths[level] = path
        for ct in CELL_TYPES:
            records.append({'record_type': 'selected_ct', 'level': level, 'category': ct, 'value': int(np.sum(original_ct[selected] == ct))})
            for hour in range(24):
                count = int(np.sum((original_ct[selected] == ct) & (hour_bins[selected] == hour)))
                records.append({'record_type': 'selected_ct_phase', 'level': level, 'category': f'{ct}|{hour:02d}', 'value': count})
        previous = current
    return (paths, records)

def candidate_after_topk(mask, tf_names, gene_names, k=20):
    csc = mask.tocsc()
    total = 0
    for g in range(csc.shape[1]):
        rows = csc.indices[csc.indptr[g]:csc.indptr[g + 1]]
        if len(rows):
            rows = rows[np.asarray([tf_names[r] != gene_names[g] for r in rows], dtype=bool)]
        total += min(k, len(rows))
    return int(total)

def build_gene_axes(genes, tf_names, variance, skeleton_path, output):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    if len(gene_to_idx) != len(genes):
        raise PreparationError('duplicate genes')
    missing = [t for t in tf_names if t not in gene_to_idx]
    if missing:
        raise PreparationError(f'{len(missing)} skeleton TFs absent from RNA')
    tf_gene_indices = np.asarray([gene_to_idx[t] for t in tf_names], dtype=np.int64)
    tf_set = set(tf_gene_indices.tolist())
    tf_rank = sorted(tf_gene_indices.tolist(), key=lambda i: (-float(variance[i]), i))
    non_rank = sorted((i for i in range(len(genes)) if i not in tf_set), key=lambda i: (-float(variance[i]), i))
    ratio = len(tf_names) / len(genes)
    source = np.load(skeleton_path, allow_pickle=True)
    if not np.array_equal(decode(source['gene_names']), genes) or not np.array_equal(decode(source['tf_names']), tf_names):
        raise PreparationError('skeleton and requested gene/TF axes differ')
    if len(set(tf_names)) != len(tf_names):
        raise PreparationError('duplicate skeleton TFs')
    full = {p: csr_from_npz(source, p) for p in PREFIXES}
    for prefix, matrix in full.items():
        if (matrix.shape != (len(tf_names), len(genes)) or not np.isfinite(matrix.data).all()
                or np.any(matrix.data < 0)):
            raise PreparationError(f'invalid skeleton matrix: {prefix}')
    records = []
    manifests = {}
    previous = set()
    for level in GENE_LEVELS:
        n_tf = max(1, min(len(tf_rank), int(round(level * ratio))))
        chosen = set(tf_rank[:n_tf])
        chosen.update(non_rank[:level - n_tf])
        if len(chosen) != level:
            raise PreparationError(f'g{level} selected {len(chosen)} genes')
        if previous and (not previous.issubset(chosen)):
            raise PreparationError(f'non-nested gene axis g{level}')
        gene_indices = np.asarray(sorted(chosen), dtype=np.int64)
        selected_genes = genes[gene_indices]
        selected_tf_rows = np.asarray([i for i, t in enumerate(tf_names) if gene_to_idx[t] in chosen], dtype=np.int64)
        selected_tfs = tf_names[selected_tf_rows]
        root = output / f'g{level}'
        root.mkdir()
        np.save(root / 'gene_indices.npy', gene_indices)
        np.save(root / 'gene_names.npy', selected_genes)
        payload = {}
        nnz = {}
        for prefix, matrix in full.items():
            sliced = matrix[selected_tf_rows, :][:, gene_indices].tocsr()
            payload[f'{prefix}_data'] = sliced.data
            payload[f'{prefix}_indices'] = sliced.indices
            payload[f'{prefix}_indptr'] = sliced.indptr
            payload[f'{prefix}_shape'] = np.asarray(sliced.shape, dtype=np.int64)
            nnz[prefix] = int(sliced.nnz)
        for name in ('peak_accessibility_O_p', 'peak_names', 'format_version'):
            payload[name] = source[name]
        payload['tf_names'] = selected_tfs.astype(object)
        payload['gene_names'] = selected_genes.astype(object)
        skel = root / 'skeleton_integrated.npz'
        np.savez_compressed(skel, **payload)
        selected_mask = sparse.csr_matrix((payload['tfgb_data'], payload['tfgb_indices'], payload['tfgb_indptr']), shape=tuple(payload['tfgb_shape']))
        after = candidate_after_topk(selected_mask, selected_tfs.astype(str), selected_genes.astype(str), 20)
        if len(selected_tfs) == 0 or after == 0:
            raise PreparationError(f'g{level} has no usable TF/candidate edges')
        record = {'record_type': 'gene_axis', 'level': level, 'category': 'retained_genes', 'value': level}
        records.extend([record, {'record_type': 'retained_tfs', 'level': level, 'category': 'TF', 'value': len(selected_tfs)}, {'record_type': 'candidate_edges_before_top_k', 'level': level, 'category': 'edges', 'value': nnz['tfgb']}, {'record_type': 'candidate_edges_after_top_k', 'level': level, 'category': 'edges', 'value': after}])
        manifest = {'schema_version': '1.0', 'technical_status': 'PASS', 'level': level, 'selection': 'GT-blind variance rank within TF/non-TF strata', 'retained_tfs': len(selected_tfs), 'tf_fraction': len(selected_tfs) / level, 'candidate_edges_before_top_k': nnz['tfgb'], 'candidate_edges_after_top_k': after, 'gene_indices': file_record(root / 'gene_indices.npy'), 'gene_names': file_record(root / 'gene_names.npy'), 'skeleton': file_record(skel)}
        write_json(root / 'axis_manifest.json', manifest)
        manifests[level] = manifest
        previous = chosen
    return (manifests, records)

def render_visualization(output, records, input_hashes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    vis = output / 'visualization'
    vis.mkdir()
    fields = ['record_type', 'level', 'category', 'value']
    with (vis / 'source_data.csv').open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    gene = [r for r in records if r['record_type'] in {'retained_tfs', 'candidate_edges_after_top_k'}]
    levels = list(GENE_LEVELS)
    tf = [next((r['value'] for r in gene if r['record_type'] == 'retained_tfs' and r['level'] == x)) for x in levels]
    edges = [next((r['value'] for r in gene if r['record_type'] == 'candidate_edges_after_top_k' and r['level'] == x)) for x in levels]
    ct = np.asarray([[next((r['value'] for r in records if r['record_type'] == 'selected_ct' and r['level'] == n and (r['category'] == c))) for c in CELL_TYPES] for n in CELL_LEVELS])
    phase = np.asarray([[r['value'] for r in records if r['record_type'] == 'selected_ct_phase' and r['level'] == n] for n in CELL_LEVELS])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), layout='constrained')
    axs[0].plot(levels, tf, marker='o', color='#385581', label='Retained TFs')
    ax2 = axs[0].twinx()
    ax2.plot(levels, edges, marker='s', color='#E79732', label='Top-k candidate edges')
    axs[0].set(xlabel='Genes', ylabel='Retained TFs', title='Nested gene complexity')
    ax2.set_ylabel('Candidate edges')
    im = axs[1].imshow(ct / np.asarray(CELL_LEVELS)[:, None], aspect='auto', vmin=0, vmax=0.3, cmap='Blues')
    axs[1].set(xticks=range(4), xticklabels=CELL_TYPES, yticks=range(5), yticklabels=[f'{n:,}' for n in CELL_LEVELS], xlabel='Original CT', ylabel='Total cells', title='Cross-CT composition')
    fig.colorbar(im, ax=axs[1], label='Cell fraction')
    axs[2].plot(CELL_LEVELS, phase.min(1), marker='o', label='Minimum')
    axs[2].plot(CELL_LEVELS, phase.max(1), marker='o', label='Maximum')
    axs[2].set(xlabel='Total cells', ylabel='Cells per CT-hour stratum', title='Phase-stratum support')
    axs[2].legend(frameon=False)
    for ax in axs:
        ax.spines[['top', 'right']].set_visible(False)
    ax2.spines['top'].set_visible(False)
    fig.savefig(vis / 'checkpoint_figure.svg', facecolor='white')
    fig.savefig(vis / 'checkpoint_figure.png', dpi=300, facecolor='white')
    plt.close(fig)
    manifest = {'schema_version': '1.0', 'stage': 'cross-CT resource-scaling input preparation', 'scientific_claim': 'Nested cell axes preserve all original CT x phase strata and gene axes scale TF and candidate-edge complexity without GT.', 'decision_supported': 'PASS permits resource-scaling training.', 'technical_status': 'PASS', 'input_hashes': input_hashes, 'parameters': {'seed': SEED, 'cell_levels': CELL_LEVELS, 'gene_levels': GENE_LEVELS}, 'plotting_code': str(Path(__file__).resolve()), 'source_data': 'source_data.csv', 'outputs': ['checkpoint_figure.svg', 'checkpoint_figure.png'], 'image_model_used': False}
    write_json(vis / 'figure_manifest.json', manifest)
    write_json(vis / 'visual_qa_report.json', {'technical_status': 'PASS', 'manual_review_status': 'PENDING', 'white_background': True, 'png_dpi': 300, 'editable_svg': True})
    (vis / 'decision.md').write_text('# Decision\n\n**TECHNICAL PASS; VISUAL REVIEW PENDING — nested cross-CT resource-scaling axes validated.**\n', encoding='utf-8')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    base = a.base_input.resolve()
    out = a.output.resolve()
    if out.exists():
        raise PreparationError(f'refusing to overwrite: {out}')
    required = [base / n for n in ('expr_final.npy', 'gene_names.npy', 'phase.npy', 'phase_kappa.npy', 'cell_type.npy', 'log_library_size.npy', 'batch.npy', 'condition.npy', 'skeleton_integrated.npz')]
    for x in required:
        if not x.is_file():
            raise PreparationError(f'missing input: {x}')
    out.mkdir(parents=True)
    (out / 'cell_axes').mkdir()
    (out / 'gene_axes').mkdir()
    expr = np.load(base / 'expr_final.npy', mmap_mode='r')
    genes = decode(np.load(base / 'gene_names.npy', allow_pickle=True))
    cells = decode(np.load(base / 'cell_type.npy', allow_pickle=True))
    phase = np.load(base / 'phase.npy').reshape(-1)
    if expr.shape != (20000, 20000) or len(genes) != 20000 or len(cells) != 20000:
        raise PreparationError(f'unexpected frozen shape {expr.shape}')
    variance = variance_rank(expr)
    np.save(out / 'gene_variance.npy', variance)
    cell_paths, cell_records = build_cell_axes(cells, hours_from_phase(phase), out / 'cell_axes')
    z = np.load(base / 'skeleton_integrated.npz', allow_pickle=True)
    tf_names = decode(z['tf_names'])
    gene_manifests, gene_records = build_gene_axes(genes, tf_names, variance, base / 'skeleton_integrated.npz', out / 'gene_axes')
    hashes = {x.name: file_record(x) for x in required}
    manifest = {'schema_version': '1.0', 'artifact': 'circagrn_crossct_resource_prepared_inputs', 'technical_status': 'PASS', 'created_at_utc': utc_now(), 'base_input': str(base), 'seed': SEED, 'cell_levels': list(CELL_LEVELS), 'gene_levels': list(GENE_LEVELS), 'cell_axes': {str(k): file_record(v) for k, v in cell_paths.items()}, 'gene_axes': {str(k): v for k, v in gene_manifests.items()}, 'input_hashes': hashes, 'gt_read': False}
    write_json(out / 'prepared_inputs_manifest.json', manifest)
    render_visualization(out, cell_records + gene_records, hashes)
    print(json.dumps({'technical_status': 'PASS', 'output': str(out)}, ensure_ascii=False))
    return 0
if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except PreparationError as e:
        print(f'TECHNICAL FAIL: {e}', file=__import__('sys').stderr)
        raise SystemExit(2)
