"""Export cell-aligned ClockVAE arrays and phase annotations without overwriting prior results."""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
import anndata as ad

logger = logging.getLogger(__name__)


def _rad_to_hour(rad: np.ndarray) -> np.ndarray:
    """Convert radians to hours on the 24-hour circle."""
    return np.mod(rad, 2.0 * np.pi) / (2.0 * np.pi) * 24.0


def _log_phase_stats(tag: str, pred_rad: np.ndarray, pred_h: np.ndarray) -> None:
    """Log exported angle and hour ranges."""
    logger.info(
        "[%s] pred_rad : min=%.4f  max=%.4f  (expect [-π,π] or [0,2π])",
        tag, float(pred_rad.min()), float(pred_rad.max()),
    )
    logger.info(
        "[%s] pred_h   : min=%.4f  max=%.4f  (expect [0, 24))",
        tag, float(pred_h.min()), float(pred_h.max()),
    )
    if pred_h.min() < 0.0:
        logger.warning(
            "[%s] pred_h contains negative values (min=%.4f). "
            "Check normalization with _rad_to_hour().",
            tag, float(pred_h.min()),
        )
    if pred_h.max() >= 24.0:
        logger.warning(
            "[%s] pred_h reaches or exceeds 24 (max=%.4f)",
            tag, float(pred_h.max()),
        )


def _get_mu_1d(result: Dict[str, np.ndarray]) -> np.ndarray:
    """Recover posterior mean radians directly or with atan2(sin, cos)."""
    if "mu_1d" in result:
        return result["mu_1d"].astype(np.float32)

    mu = result["mu"]
    if mu.ndim == 1:

        logger.debug("_get_mu_1d: using legacy one-dimensional radians")
        return mu.astype(np.float32)
    elif mu.ndim == 2 and mu.shape[1] == 2:

        logger.debug("_get_mu_1d: recovering radians from the (N,2) circular embedding")
        return np.arctan2(mu[:, 1], mu[:, 0]).astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported result['mu'] shape: {mu.shape}, "
            "expected (N,) or (N, 2)"
        )


# export_latent_package


def _validate_latent(result, cell_ids):
    if (not cell_ids or any(not isinstance(v, str) or not v.strip() for v in cell_ids) or
            len(set(cell_ids)) != len(cell_ids)):
        raise ValueError("cell_ids must be nonempty and unique")
    n = len(cell_ids)
    for key in ("pred_rad", "pred_h", "kappa", "log_kappa", "z_phase"):
        values = np.asarray(result[key])
        if values.shape != (n,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid export vector: {key}")
        if not np.isfinite(values.astype(np.float32)).all():
            raise ValueError(f"Export vector exceeds float32 range: {key}")
    if np.any(result["kappa"] < 0):
        raise ValueError("kappa must be nonnegative")
    for key in ("mu_rna", "mu_atac"):
        if key in result:
            values = np.asarray(result[key])
            if values.shape != (n,) or not (np.isfinite(values).all() or np.isnan(values).all()):
                raise ValueError(f"Modality mean must be finite or entirely missing: {key}")

    if np.any(result["pred_h"] < 0) or np.any(result["pred_h"] >= 24):
        raise ValueError("Predicted hours must lie in [0, 24)")
    pred_rad = result["pred_rad"].astype(np.float32)


    pred_h_norm = _rad_to_hour(pred_rad).astype(np.float32)

    _log_phase_stats("export_latent_package", pred_rad, pred_h_norm)


    mu_arr = result["mu"]
    if mu_arr.ndim == 1:

        logger.info(
            "export_latent_package: result['mu'] is one-dimensional; "
            "converting to a two-column circular embedding"
        )
        mu_save = np.stack(
            [np.cos(mu_arr), np.sin(mu_arr)], axis=1
        ).astype(np.float32)
    elif mu_arr.ndim == 2 and mu_arr.shape[1] == 2:
        mu_save = mu_arr.astype(np.float32)
    else:
        raise ValueError(f"Unsupported result['mu'] shape: {mu_arr.shape}")


    mu_1d = _get_mu_1d(result)
    if (mu_save.shape != (n, 2) or not np.isfinite(mu_save).all() or
            mu_1d.shape != (n,) or not np.isfinite(mu_1d).all() or
            not np.allclose(np.linalg.norm(mu_save, axis=1), 1.0, atol=1e-5)):
        raise ValueError("Posterior mean must be a cell-aligned unit-circle embedding")
    hour_error = (np.asarray(result["pred_h"]) - pred_h_norm + 12.0) % 24.0 - 12.0
    if not np.allclose(hour_error, 0, atol=1e-4):
        raise ValueError("Predicted hours and radians disagree")
    if not np.allclose(result["kappa"], np.exp(result["log_kappa"]), rtol=1e-5, atol=1e-6):
        raise ValueError("Kappa and log-kappa disagree")
    posterior = np.arctan2(mu_save[:, 1], mu_save[:, 0])
    if not np.allclose(np.arctan2(np.sin(mu_1d - posterior), np.cos(mu_1d - posterior)), 0, atol=1e-5):
        raise ValueError("Posterior mean angles and embedding disagree")
    if not np.allclose(result["z_phase"], result["pred_rad"], atol=1e-6):
        raise ValueError("Legacy z_phase alias must equal predicted radians")
    return pred_rad, pred_h_norm, mu_save, mu_1d


def export_latent_package(
    result  : Dict[str, np.ndarray],
    cell_ids: list,
    out_dir : str,
) -> None:
    """Write NPY and CSV outputs after validating all required cell axes.

    stage1_phases stores predicted radians. stage1_mu stores the joint
    posterior mean as an N-by-2 cosine/sine embedding. These differ.
    The package remains pending scientific and visual acceptance."""
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite a latent export: {out}")
    pred_rad, pred_h_norm, mu_save, mu_1d = _validate_latent(result, cell_ids)
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "cell_ids.npy", np.asarray(cell_ids, dtype=str), allow_pickle=False)


    np.save(out / "stage1_phases.npy", pred_rad)
    np.save(out / "stage1_kappa.npy",  result["kappa"].astype(np.float32))
    np.save(out / "stage1_mu.npy",     mu_save)

    np.save(out / "stage1_z_phase.npy",
            result["z_phase"].astype(np.float32))

    if "mu_rna" in result:
        np.save(out / "stage1_mu_rna.npy",
                result["mu_rna"].astype(np.float32))
    if "mu_atac" in result:
        np.save(out / "stage1_mu_atac.npy",
                result["mu_atac"].astype(np.float32))


    df_data: dict = {
        "cell_id"    : cell_ids,
        "pred_rad"   : pred_rad,
        "pred_h_norm": pred_h_norm,
        "pred_h"     : result["pred_h"],
        "kappa"      : result["kappa"],
        "mu_rad"     : mu_1d,
        "log_kappa"  : result["log_kappa"],
        "z_phase"    : result["z_phase"],
    }
    if "mu_rna" in result:
        df_data["mu_rna"]  = result["mu_rna"]
    if "mu_atac" in result:
        df_data["mu_atac"] = result["mu_atac"]

    df = pd.DataFrame(df_data)
    df.to_csv(out / "stage1_phases_full.csv", index=False)

    logger.info(
        "Latent package saved to %s\n"
        "  stage1_mu.npy shape : %s  (circular embedding [cos(theta), sin(theta)])\n"
        "  pred_h_norm summary   : mean=%.2f h  std=%.2f h  "
        "min=%.2f h  max=%.2f h\n"
        "  kappa       summary   : mean=%.3f  median=%.3f",
        out_dir,
        mu_save.shape,
        pred_h_norm.mean(), pred_h_norm.std(),
        pred_h_norm.min(),  pred_h_norm.max(),
        result["kappa"].mean(),
        float(np.median(result["kappa"])),
    )


# save_anndata_with_latent


def save_anndata_with_latent(
    adata_path : str,
    result     : Dict[str, np.ndarray],
    out_path   : str,
    *,
    cell_ids: list[str],
) -> None:
    """Annotate an AnnData only when its cell IDs exactly match the inference axis."""
    if Path(out_path).exists():
        raise FileExistsError(f"Refusing to overwrite AnnData: {out_path}")
    _validate_latent(result, cell_ids)
    adata = ad.read_h5ad(adata_path)
    if (not adata.obs_names.is_unique or cell_ids != adata.obs_names.astype(str).tolist() or
            len(result["pred_rad"]) != len(adata)):
        raise ValueError("Inference and AnnData cell identity axes differ")
    assert len(adata) == len(result["pred_rad"]), (
        f"Cell-count mismatch: adata={len(adata)}, "
        f"result={len(result['pred_rad'])}"
    )

    pred_rad    = result["pred_rad"].astype(np.float32)
    pred_h_norm = _rad_to_hour(pred_rad).astype(np.float32)
    mu_1d       = _get_mu_1d(result)

    _log_phase_stats("save_anndata_with_latent", pred_rad, pred_h_norm)


    adata.obs["pred_h"    ] = pred_h_norm
    adata.obs["pred_h_norm"] = pred_h_norm
    adata.obs["pred_rad"  ] = pred_rad
    adata.obs["kappa"     ] = result["kappa"].astype(np.float32)
    adata.obs["cos_phase" ] = np.cos(pred_rad).astype(np.float32)
    adata.obs["sin_phase" ] = np.sin(pred_rad).astype(np.float32)
    adata.obs["mu_rad"    ] = mu_1d
    adata.obs["z_phase"   ] = result["z_phase"].astype(np.float32)

    if "mu_rna" in result:
        adata.obs["mu_rna"] = result["mu_rna"].astype(np.float32)
    if "mu_atac" in result:
        adata.obs["mu_atac"] = result["mu_atac"].astype(np.float32)

    adata.write_h5ad(out_path)
    logger.info("Phase-annotated AnnData saved: %s", out_path)
