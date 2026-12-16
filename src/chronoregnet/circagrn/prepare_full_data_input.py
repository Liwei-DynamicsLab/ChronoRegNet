"""Create a versioned uncertainty-aware Stage2 input without copying large files."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np

from chronoregnet.circagrn.input_identity import reject_transposed_rna


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pooling_module(path: Path):
    spec = importlib.util.spec_from_file_location("stage1_knn_pool_sum", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load pooling module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(existing_input_dir: Path, phase_estimates: Path, neighbor_idx: Path,
            pooling_module: Path, output_dir: Path) -> Path:
    existing_input_dir = existing_input_dir.resolve()
    output_dir = output_dir.resolve()
    required = (
        existing_input_dir / "expr_final.npy",
        existing_input_dir / "phase.npy",
        existing_input_dir / "gene_names.npy",
        phase_estimates,
        neighbor_idx,
        pooling_module,
    )
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing))
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite derived input: {output_dir}")
    checked = {}
    for name in ("expr_final.npy", "log_library_size.npy"):
        path = existing_input_dir / name
        if path.is_file():
            checked[name] = sha256(path)
            reject_transposed_rna(checked[name])
    with np.load(phase_estimates) as estimates:
        needed = {"z_hat_source", "kappa_source"}
        if not needed.issubset(estimates.files):
            raise ValueError(
                f"Phase estimates lack {sorted(needed - set(estimates.files))}")
        source_phase = estimates["z_hat_source"].astype(np.float32)
        source_kappa = estimates["kappa_source"].astype(np.float32)
    neighbors = np.load(neighbor_idx)
    if (neighbors.ndim != 2 or not np.issubdtype(neighbors.dtype, np.integer)
            or np.any(neighbors < 0) or np.any(neighbors >= len(source_phase))):
        raise ValueError("neighbor indices must be a two-dimensional integer array within the source axis")
    neighbors = neighbors.astype(np.int64, copy=False)
    pooling = load_pooling_module(pooling_module)
    phase, kappa = pooling.uncertainty_weighted_pool_phase(
        source_phase, source_kappa, neighbors)
    n = np.load(existing_input_dir / "phase.npy", mmap_mode="r").shape[0]
    if len(phase) != n or len(kappa) != n or neighbors.shape[0] != n:
        raise ValueError("Derived phase posterior is not aligned to the existing input")
    output_dir.mkdir(parents=True, exist_ok=False)

    inherited = []
    for source in sorted(existing_input_dir.iterdir()):
        if not source.is_file() or source.name in {
            "phase.npy", "phase_h.npy", "phase_kappa.npy", "knn_neighbor_idx.npy", "phase_posterior_manifest.json",
            "transfer_manifest.json", "source_transfer_manifest.json",
        }:
            continue
        destination = output_dir / source.name
        try:
            os.link(source, destination)
            method = "hardlink"
        except OSError:
            shutil.copy2(source, destination)
            method = "copy"
        inherited.append({
            "name": source.name,
            "bytes": source.stat().st_size,
            "sha256": checked.get(source.name) or sha256(source),
            "transfer_method": method,
        })
    source_transfer = existing_input_dir / "transfer_manifest.json"
    if source_transfer.is_file():
        shutil.copy2(source_transfer, output_dir / "source_transfer_manifest.json")

    np.save(output_dir / "phase.npy", phase)
    np.save(output_dir / "phase_kappa.npy", kappa)
    np.save(output_dir / "knn_neighbor_idx.npy", neighbors)

    derived_files = {}
    for name in ("phase.npy", "phase_kappa.npy", "knn_neighbor_idx.npy"):
        path = output_dir / name
        derived_files[name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    manifest = {
        "schema_version": 1,
        "status": "PASS",
        "operation": "reuse_frozen_stage2_observation_and_pool_von_Mises_posterior",
        "existing_input_dir": str(existing_input_dir),
        "output_dir": str(output_dir),
        "n_profiles": int(n),
        "phase_aggregation": "mean_von_Mises_first_moment_over_self_plus_K_neighbours",
        "large_files_reused_without_content_change": True,
        "source": {
            "phase_estimates": {"path": str(Path(phase_estimates).resolve()),
                                "sha256": sha256(Path(phase_estimates))},
            "neighbor_idx": {"path": str(Path(neighbor_idx).resolve()),
                             "sha256": sha256(Path(neighbor_idx))},
            "pooling_module": {"path": str(Path(pooling_module).resolve()),
                               "sha256": sha256(Path(pooling_module))},
        },
        "inherited_files": inherited,
        "derived_files": derived_files,
    }
    manifest_path = output_dir / "phase_posterior_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing_input_dir", type=Path, required=True)
    parser.add_argument("--phase_estimates", type=Path, required=True)
    parser.add_argument("--neighbor_idx", type=Path, required=True)
    parser.add_argument("--pooling_module", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    path = prepare(**vars(args))
    print(f"STAGE2_FULL_DATA_INPUT_PREPARED: {path}", flush=True)


if __name__ == "__main__":
    main()
