"""Validate recorded cell axes and overlap-safe resampling blocks."""
import json
from pathlib import Path
import re

import numpy as np

from chronoregnet._execution.execution import file_record


# The historical Simulation 1 transfer was internally consistent but its RNA axes
# were reversed. Reject only those exact counts, jittered expression and depths.
_TRANSPOSED_RNA = frozenset({
    "63265a45ce18a24c5210ffaaccea27aa1d7e5ea5b704421a57328093db60e3e0",
    "a2f678970d909d52b652bc6511e61a674fa2040e045f0c8f3d7d2fa3cd2336f4",
    "9d9259b2d6c61c92226098e4d6f70d6ce3b1752f64687cbe3643697556d31ed9",
})


def reject_transposed_rna(digest):
    if digest.lower() in _TRANSPOSED_RNA:
        raise ValueError("Known transposed Simulation 1 RNA cache. Rebuild from verified cells-by-genes counts.")


def pooled_digest(path, shape):
    """A square count cache cannot establish its axes from its dimensions."""
    manifest = path.with_name("pooling_manifest.json")
    square = shape[0] == shape[1]
    if square and not manifest.is_file():
        raise ValueError("Square pooled RNA requires pooling_manifest.json from a verified pool")
    record = json.loads(manifest.read_text(encoding="utf-8-sig")) if manifest.is_file() else {}
    if square:
        labeled = record.get("input_mode") == "registered_h5ad"
        measured = (record.get("input_mode") == "matrix_market"
                    and record.get("raw_and_pooled_umi_verified") is True)
        if (not (labeled or measured) or record.get("cell_axis_verified") is not True
                or record.get("rna_orientation") not in ("cells_by_genes", "genes_by_cells")
                or record.get("schema_version") != "1.1"):
            raise ValueError("Rebuild the square RNA pool with explicit, verified cell and gene axes")
    digest = file_record(path)["sha256"]
    reject_transposed_rna(digest)
    if square or "pooled_counts" in record:
        if record.get("pooled_counts", {}).get("sha256") != digest:
            raise ValueError("Pooled RNA checksum differs from its verified manifest")
    return digest


def cell_axis(values, *, unique=True):
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or values.dtype.kind not in ('U', 'S', 'O'):
        raise ValueError('cell IDs must be a non-empty string vector')
    if any(not isinstance(value, (str, np.str_)) or not value.strip() for value in values):
        raise ValueError('cell IDs must be non-empty strings, not positional integers')
    values = values.astype(str)
    if unique and len(np.unique(values)) != len(values):
        raise ValueError('cell IDs must be unique before resampling')
    return values


def verify_handoff(args, n, mask):
    manifest_path = getattr(args, 'transfer_manifest', None)
    ids_path = getattr(args, 'cell_ids', None)
    if manifest_path is None or ids_path is None:
        raise ValueError('verified transfer_manifest and cell_ids are required; do not synthesize missing IDs')
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('status') != 'PASS' or not isinstance(manifest.get('files'), dict):
        raise ValueError('handoff must identify a passed, hash-registered input package')
    files = manifest['files']

    def verify(path):
        path = Path(path)
        record = files.get(path.name)
        if not isinstance(record, dict):
            raise ValueError(f'input is not registered in the handoff: {path.name}')
        current = file_record(path)
        reject_transposed_rna(current["sha256"])
        expected = record.get('sha256')
        if (not isinstance(expected, str) or re.fullmatch(r'[0-9a-fA-F]{64}', expected) is None
                or expected.lower() != current['sha256']
                or record.get('size_bytes', record.get('bytes')) != current['bytes']):
            raise ValueError(f'handoff input content changed: {path.name}')
        return current

    records = []
    for name in ('rna_expression', 'gene_names', 'phase', 'phase_kappa', 'cell_type',
                 'condition', 'batch', 'log_library_size', 'keep_mask', 'skeleton', 'cell_ids'):
        path = getattr(args, name, None)
        if path is not None:
            records.append(verify(path))
    ids = cell_axis(np.load(ids_path, allow_pickle=True))
    if mask is not None and (mask.ndim != 1 or mask.dtype != np.bool_
                             or len(mask) != len(ids) or int(mask.sum()) != n):
        raise ValueError('keep mask does not match the source axis and retained expression rows')
    neighbors_path = Path(manifest_path).parent / 'knn_neighbor_idx.npy'
    records.append(verify(neighbors_path))
    neighbors = np.load(neighbors_path, allow_pickle=False)
    if (neighbors.ndim != 2 or len(neighbors) != len(ids) or neighbors.dtype.kind not in ('i', 'u')
            or np.any(neighbors < 0) or np.any(neighbors >= len(ids))):
        raise ValueError('KNN indices must refer to the registered source-cell axis')
    if (neighbors.shape[1] == 0 or np.any(neighbors == np.arange(len(ids))[:, None])
            or (neighbors.shape[1] > 1 and np.any(np.diff(np.sort(neighbors, axis=1), axis=1) == 0))):
        raise ValueError('KNN rows must contain distinct neighbors and exclude the center cell')
    members = np.column_stack([ids, ids[neighbors]])
    if len(ids) != n:
        if mask is None or len(mask) != len(ids) or int(mask.sum()) != n:
            raise ValueError('registered cell IDs do not align with retained observations')
        ids, members = ids[mask], members[mask]
    return ids, members, dict(status='PASS', manifest=file_record(manifest_path), inputs=records,
                             verification='Exact registered input bytes and source IDs; no inferred cell identities')


def verify_blocks(ids, members, labels, label_ids):
    ids = cell_axis(ids)
    if not np.array_equal(ids, cell_axis(label_ids)):
        raise ValueError('block-label cell IDs differ from the unit input axis')
    labels, members = np.asarray(labels), np.asarray(members)
    if labels.ndim != 1 or len(labels) != len(ids):
        raise ValueError('block labels must align with cell IDs')
    if any(value is None or str(value).strip().lower() in ('', 'nan', 'none') for value in labels):
        raise ValueError('block labels must not be missing')
    if (members.ndim != 2 or len(members) != len(ids) or members.shape[1] < 1
            or not np.array_equal(members[:, 0], ids)):
        raise ValueError('pool members must include each identified center in the first column')
    if any(not isinstance(value, (str, np.str_)) or not value.strip() for value in members.ravel()):
        raise ValueError('pool members must contain source cell IDs')
    unique, normalized = np.unique(labels.astype(str), return_inverse=True)
    if len(unique) < 2:
        raise ValueError('at least two non-overlapping blocks are required for a block bootstrap')
    owner = {}
    conflicts = set()
    for block, row in zip(normalized, members):
        for source in row:
            previous = owner.setdefault(source, int(block))
            if previous != block:
                conflicts.add(source)
    if conflicts:
        raise ValueError(f'{len(conflicts)} source cells occur across bootstrap blocks; independence is not established')
    return dict(status='PASS', n_blocks=len(unique), n_source_cells=len(owner), shared_sources_across_blocks=0,
        interpretation='Source-cell overlap excluded; this does not establish independent biological replicates')
