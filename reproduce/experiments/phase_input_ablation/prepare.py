"""Reconstruct the matched S10 cohort and subset only verified corrected observations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
HASHES = json.loads((ROOT / "checksums.json").read_text(encoding="utf-8"))


def verify(path, record):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if path.stat().st_size != record["bytes"] or digest.hexdigest() != record["sha256"]:
        raise ValueError(f"Unverified or stale S10 input: {path.name}")


def select_centers(cell_types, sampling_zt):
    rng = np.random.default_rng(PROTOCOL["selection_seed"])
    selected = []
    for ct in PROTOCOL["ct_order"]:
        idx = np.flatnonzero(cell_types == ct)
        if len(idx) != 5000:
            raise ValueError(f"Expected 5,000 original cells for {ct}")
        zt, counts = np.unique(sampling_zt[idx], return_counts=True)
        n = PROTOCOL["profiles_per_CT"]
        exact = counts * n / len(idx)
        quotas = np.floor(exact).astype(int)
        order = np.argsort(-(exact - quotas), kind="stable")
        quotas[order[:n - quotas.sum()]] += 1
        for time, quota in zip(zt, quotas):
            selected.extend(rng.choice(idx[sampling_zt[idx] == time], size=quota, replace=False))
    return np.sort(np.array(selected, dtype=np.int64))


def common_source_mask(phases):
    """Intersect forward support before transport. Do not filter destinations."""
    mask = np.ones(len(phases["clockvae"]), dtype=bool)
    spec = PROTOCOL["fit"]
    for arm in PROTOCOL["arms"]:
        theta = np.asarray(phases[arm], dtype=float)
        if theta.shape != mask.shape or not np.isfinite(theta).all():
            raise ValueError("Invalid phase axis")
        gap = np.mod(theta[None, :] - theta[:, None], 2 * np.pi)
        mask &= ((gap >= spec["min_phase_gap"]) & (gap <= spec["max_phase_gap"])).any(axis=1)
    return mask


def cohort(inputs):
    for name, record in HASHES["phase_inputs"].items():
        verify(inputs / name, record)
    metadata = pd.read_csv(inputs / "cell_metadata.csv", dtype={"cell_id": str})
    barcodes = (inputs / "rna_barcodes.txt").read_text(encoding="utf-8-sig").splitlines()
    if len(set(barcodes)) != 20000 or barcodes != metadata.cell_id.tolist():
        raise ValueError("Cell identifiers or row order differ")
    ct = metadata.cell_type.to_numpy()
    zt = np.load(inputs / "sample_zt.npy")[np.load(inputs / "sample_ids.npy")]
    selected = select_centers(ct, zt)
    neighbors = np.load(inputs / "knn_neighbor_idx_sum.npy")
    if neighbors.shape != (len(ct), PROTOCOL["pool_neighbors"]):
        raise ValueError("Unexpected neighbor dimensions")
    members = np.column_stack((selected, neighbors[selected]))
    if ((members < 0).any() or (members >= len(ct)).any()
            or not np.all(ct[members] == ct[selected, None])
            or not np.all(np.diff(np.sort(members, axis=1), axis=1) > 0)):
        raise ValueError("Invalid fixed pool membership")
    with np.load(inputs / "phase_estimates_sum.npz") as estimates:
        vectors = {"clockvae": estimates["z_hat_source"].astype(float),
                   "direct_zt": zt * np.pi / 12,
                   "true_phase": np.load(inputs / "theta_true.npy").reshape(-1)}
    pooled = {}
    for arm, phase in vectors.items():
        moment = np.mean(np.exp(1j * phase[members]), axis=1)
        if not np.all(np.abs(moment) > 1e-12):
            raise ValueError(f"Undefined circular mean for {arm}")
        pooled[arm] = np.mod(np.angle(moment), 2 * np.pi).astype(np.float32)
    return metadata, selected, pooled


def check_ids(ids, ct):
    if ids.ndim != 1 or ids.dtype.kind != "U":
        raise ValueError("Expected a vector of string identifiers")
    canonical = ("\n".join(ids) + "\n").encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != HASHES["prepared"][ct]["cell_ids_sha256"]:
        raise ValueError(f"Unexpected cell identity or order for {ct}")


def verify_unit(unit, ct):
    module = unit / "module_a"
    for name, record in HASHES["prepared"][ct].items():
        if name.endswith(".npy"):
            folder = module if name in ("gene_names.npy", "technical_corrected_expression.npy") else unit
            verify(folder / name, record)
    for folder in (unit, module):
        check_ids(np.load(folder / "cell_ids.npy"), ct)


def prepare(inputs, corrected, output):
    metadata, selected, pooled = cohort(inputs)
    genes = (inputs / "gene_names.txt").read_text(encoding="utf-8-sig").splitlines()
    types = metadata.cell_type.to_numpy()
    output.mkdir(parents=True, exist_ok=False)
    for ct in PROTOCOL["ct_order"]:
        # Match against the corrected 5,000-row cache before selecting 1,000 rows.
        source = corrected / ct / "module_a"
        expression = source / "technical_corrected_expression.npy"
        verify(expression, HASHES["corrected_module_a"][ct])
        verify(source / "gene_names.npy", HASHES["prepared"][ct]["gene_names.npy"])
        gene_axis = np.load(source / "gene_names.npy")
        if gene_axis.tolist() != genes:
            raise ValueError("Expression and RNA gene axes differ")
        take = types[selected] == ct
        centers = selected[take]
        ids = metadata.cell_id.to_numpy(dtype=str)[centers]
        check_ids(ids, ct)
        local = np.searchsorted(np.flatnonzero(types == ct), centers)
        values = np.load(expression, mmap_mode="r")[local].astype(np.float32)
        phases = {arm: theta[take] for arm, theta in pooled.items()}
        mask = common_source_mask(phases)
        if mask.sum() != PROTOCOL["source_mask_counts"][ct]:
            raise ValueError(f"Source coverage differs for {ct}")
        unit = output / ct
        module = unit / "module_a"
        module.mkdir(parents=True)
        np.save(module / "technical_corrected_expression.npy", values)
        np.save(module / "gene_names.npy", gene_axis)
        np.save(module / "cell_ids.npy", ids)
        np.save(unit / "cell_ids.npy", ids)
        np.save(unit / "global_indices.npy", centers)
        np.save(unit / "phase_kappa.npy", np.ones(len(centers), np.float32))
        np.save(unit / "source_mask.npy", mask)
        for arm, theta in phases.items():
            np.save(unit / f"{arm}_phase.npy", theta)
        verify_unit(unit, ct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.inputs, args.corrected, args.output)
