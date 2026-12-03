"""Export deterministic phase predictions and latent posterior summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np



from .inference.decoder_export import export_latent_package
from .inference.latent import infer_latent, load_model


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ClockVAE Stage1 phase and confidence export"
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument(
        "--cell_metadata",
        type=Path,
        required=True,
        help="Row-aligned Stage2 cell_metadata.csv containing unique cell IDs",
    )
    parser.add_argument("--cell_id_col", default="cell_id")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--rna-only", action="store_true",
        help="Use only RNA, including when applying a paired checkpoint to RNA-only input",
    )
    return parser.parse_args(argv)


def load_unique_cell_ids(
    metadata_path: Path,
    cell_id_col: str,
    expected_cells: int,
) -> list[str]:
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or cell_id_col not in reader.fieldnames:
            raise ValueError(
                f"Metadata column {cell_id_col!r} is missing from "
                f"{metadata_path}; columns={reader.fieldnames}"
            )
        cell_ids = [(row[cell_id_col] or "").strip() for row in reader]

    if len(cell_ids) != expected_cells:
        raise ValueError(
            "cell_metadata.csv is not row-aligned with Stage1 matrices: "
            f"metadata={len(cell_ids)}, matrices={expected_cells}"
        )
    if any(not value for value in cell_ids):
        raise ValueError(f"{cell_id_col!r} contains empty values")
    if len(set(cell_ids)) != len(cell_ids):
        raise ValueError(
            f"{cell_id_col!r} must be globally unique; "
            f"observed {len(cell_ids) - len(set(cell_ids))} duplicate rows"
        )
    return cell_ids


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite inference output: {args.out}")
    required = [
        args.ckpt,
        args.data_dir / "x_rna.npy",
        args.data_dir / "ct_labels.npy",
        args.cell_metadata,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))
    if args.batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    model, _, device = load_model(str(args.ckpt), args.device)
    rna_only = getattr(args, "rna_only", False) or not model.use_atac
    if rna_only and not model.use_rna:
        raise ValueError("RNA-only inference requires a checkpoint with an RNA encoder")
    atac_path = args.data_dir / "x_atac.npy"
    if not rna_only:
        if not atac_path.is_file():
            raise FileNotFoundError(
                "This checkpoint expects x_atac.npy; use --rna-only to explicitly infer from RNA")
        required.append(atac_path)
    x_rna = np.load(args.data_dir / "x_rna.npy", mmap_mode="r")
    x_atac = np.load(atac_path, mmap_mode="r") if not rna_only else None
    cell_type = np.load(args.data_dir / "ct_labels.npy", allow_pickle=False)
    if ((x_atac is not None and x_rna.shape[0] != x_atac.shape[0])
            or x_rna.shape[0] != len(cell_type)):
        raise ValueError(
            "Cell-axis mismatch: "
            f"RNA={x_rna.shape}, ATAC={None if x_atac is None else x_atac.shape}, "
            f"labels={cell_type.shape}"
        )

    condition_path = args.data_dir / "condition_ids.npy"
    condition = (
        np.load(condition_path, allow_pickle=False)
        if condition_path.is_file()
        else None
    )
    if condition is not None and len(condition) != x_rna.shape[0]:
        raise ValueError("condition_ids.npy is not aligned with cells")

    cell_ids = load_unique_cell_ids(
        metadata_path=args.cell_metadata,
        cell_id_col=args.cell_id_col,
        expected_cells=x_rna.shape[0],
    )

    matrix_ids_path = args.data_dir / "cell_ids.npy"
    if not matrix_ids_path.is_file():
        raise FileNotFoundError("Input matrices require a registered cell_ids.npy axis")
    matrix_ids = np.load(matrix_ids_path, allow_pickle=False)
    if matrix_ids.ndim != 1 or matrix_ids.astype(str).tolist() != cell_ids:
        raise ValueError("Input matrix cell_ids.npy and export metadata differ in identity or order")

    LOGGER.info(
        "Load Stage1 model | cells=%d RNA=%d ATAC=%d device=%s",
        x_rna.shape[0],
        x_rna.shape[1],
        x_atac.shape[1] if x_atac is not None else 0,
        args.device or "auto",
    )
    result = infer_latent(
        model=model,
        x_rna=x_rna,
        x_atac=x_atac,
        ct_label=cell_type,
        cond_label=condition,
        batch_size=args.batch_size,
        device=device,
    )
    export_latent_package(result=result, cell_ids=cell_ids, out_dir=str(args.out))
    with (args.out / "cell_id_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "schema_version": "1.0",
                "cell_id_source": str(args.cell_metadata.resolve()),
                "cell_id_column": args.cell_id_col,
                "cell_metadata_sha256": sha256_file(args.cell_metadata),
                "n_cells": len(cell_ids),
                "cell_ids_unique": True,
                "sample_ids_used_as_cell_ids": False,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )

    expected = (
        "stage1_phases.npy",
        "stage1_kappa.npy",
        "stage1_mu.npy",
        "stage1_z_phase.npy",
        "stage1_phases_full.csv",
    )
    absent = [name for name in expected if not (args.out / name).is_file()]
    if absent:
        raise RuntimeError("Latent export is incomplete: " + ", ".join(absent))
    inputs = list(required) + [matrix_ids_path]
    if condition_path.is_file():
        inputs.append(condition_path)
    manifest = {
        "status": "INFERENCE_COMPLETE_PENDING_QA",
        "phase_source": "theta_hat; radians",
        "mu_source": "joint posterior mean; unit-circle embedding, not high-dimensional UMAP",
        "cell_axis_verified": True,
        "input_modalities": ["RNA"] if rna_only else ["RNA", "ATAC"],
        "checkpoint_modalities": [name for name, enabled in
                                  (("RNA", model.use_rna), ("ATAC", model.use_atac)) if enabled],
        "rna_only_override": bool(getattr(args, "rna_only", False)),
        "inputs": {str(p.resolve()): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                   for p in inputs},
        "outputs": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                    for p in sorted(args.out.iterdir()) if p.is_file()},
    }
    (args.out / "inference_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    LOGGER.info("Stage1 phase export complete: %s", args.out)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
