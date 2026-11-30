"""Command-line entry point for chronoregnet.skeleton."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import scipy.sparse as sp

from .builder import build_skeleton, validate_resume
from .config import load_config
from .real_liver import _decode, _registered_columns, load_axes, load_tf_axis
from .util import atomic_json


def preflight(config_path: str | Path, *, allow_resume: bool = False) -> dict[str, object]:
    config = load_config(config_path)
    required = [
        config.peaks_csv, config.gene_names, config.peak_gene_map, config.h5ad,
        config.raw_h5, config.metadata_csv, config.tf_catalog, config.palette,
    ]
    if config.tss_bed is not None:
        required.append(config.tss_bed)
    prior = config.raw["prior"]
    for key in ("motif_library", "motif_to_tf_map", "genome_fasta", "genome_fai", "matrix", "tf_names", "peak_names", "gene_names"):
        if prior.get(key):
            required.append(config.prior_path(key))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing inputs: {missing}")
    peaks, _, genes, peak_gene_map = load_axes(config)
    tf_names = load_tf_axis(config, genes)
    with h5py.File(config.raw_h5, "r") as handle:
        if "matrix" not in handle:
            raise ValueError("raw HDF5 lacks /matrix")
        h5_shape = tuple(int(value) for value in handle["matrix"]["shape"][:])
        barcodes = _decode(handle["matrix"]["barcodes"][:])
        registered_columns, _ = _registered_columns(config, barcodes)
    executables: dict[str, object] = {}
    if config.provider == "motif_scan":
        scanner = prior.get("scanner", {})
        for name in (str(scanner.get("fimo_executable", "fimo")), str(scanner.get("bedtools_executable", "bedtools"))):
            executables[name] = shutil.which(name)
        if not all(executables.values()):
            raise EnvironmentError(f"required motif-scan executables are missing: {executables}")
    output_parent = config.output_dir.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    resume_eligible = False
    if config.output_dir.exists():
        marker_path = config.output_dir / "RUNNING.json"
        if allow_resume and marker_path.is_file() and not (config.output_dir / "COMPLETED.json").exists():
            validate_resume(config)
            resume_eligible = True
        else:
            raise FileExistsError(f"formal output already exists: {config.output_dir}")
    free_bytes = shutil.disk_usage(output_parent).free
    minimum_free = int(config.raw.get("minimum_free_bytes", 20_000_000_000))
    if free_bytes < minimum_free:
        raise OSError(f"free space {free_bytes} is below required {minimum_free}")
    return {
        "status": "PASS",
        "device_required": "FIMO and bedtools on PATH" if config.provider == "motif_scan" else "Python environment",
        "run_id": config.run_id,
        "provider": config.provider,
        "counts": {
            "peaks": len(peaks), "genes": len(genes), "tf_catalog_overlap": len(tf_names),
            "peak_gene_links": int(peak_gene_map.nnz), "h5_shape": h5_shape,
            "registered_cells": int(len(registered_columns)),
        },
        "executables": executables,
        "free_bytes": int(free_bytes),
        "resume_eligible": resume_eligible,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chronoregnet skeleton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "build"):
        item = subparsers.add_parser(name)
        item.add_argument("--config", required=True)
        if name == "preflight":
            item.add_argument("--report")
            item.add_argument("--resume", action="store_true")
        else:
            item.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "preflight":
        report = preflight(args.config, allow_resume=args.resume)
        if args.report:
            atomic_json(args.report, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    output = build_skeleton(args.config, resume=args.resume)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
