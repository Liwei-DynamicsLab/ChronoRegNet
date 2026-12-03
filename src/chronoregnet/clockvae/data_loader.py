"""Synthetic Stage1 inputs. Sample ZT supervises training; cell-level truth is evaluation-only."""

from __future__ import annotations
import logging
import math
import os
from typing import Optional

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset, DataLoader, Subset

logger = logging.getLogger(__name__)


SAMPLE_ZT_HOURS = [0., 4., 8., 12., 16., 20.]


def _integer_vector(values, name, n=None):
    values = np.asarray(values)
    if values.ndim != 1 or (n is not None and len(values) != n):
        raise ValueError(f"{name} must be a one-dimensional cell-aligned vector")
    if (not np.issubdtype(values.dtype, np.number) or
            np.issubdtype(values.dtype, np.complexfloating) or
            not np.isfinite(values).all() or np.any(values < 0) or
            np.any(values >= 2**63) or not np.equal(values, np.floor(values)).all()):
        raise ValueError(f"{name} must contain finite, nonnegative int64 labels")
    return values.astype(np.int64)


def _finite_matrix(values, name):
    if len(values.shape) != 2 or min(values.shape) < 1:
        raise ValueError(f"{name} must be a nonempty cells-by-features matrix")
    data = values.data if sp.issparse(values) else np.asarray(values)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains non-finite values")


def _broadcast_sample_zt(sample_ids, sample_zt_arr):
    """Broadcast sample-level hours without relabeling or truncating sample IDs."""
    sample_ids = _integer_vector(sample_ids, "sample_ids")
    sample_zt_arr = np.asarray(sample_zt_arr)
    if sample_zt_arr.ndim != 1 or not np.isfinite(sample_zt_arr).all():
        raise ValueError("sample_zt must be a finite one-dimensional vector")
    if np.any(sample_ids >= len(sample_zt_arr)):
        raise ValueError("sample_ids are outside the sample_zt axis")
    return sample_zt_arr[sample_ids].astype(np.float32)


def _load_npy(
        data_dir: str,
        fname:    str,
        required: bool = True,
) -> Optional[np.ndarray]:
    """Load a registered NumPy array, or return None for an absent optional input."""
    path = os.path.join(data_dir, fname)
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(
                f"Missing file: {path}")
        return None
    return np.load(path, mmap_mode="r")


def _validate_synthetic(x_rna, x_atac, theta_true, sample_zt):
    """Validate synthetic log1p matrices and the evaluation-only truth axis."""
    for name, matrix in (("x_rna", x_rna), ("x_atac", x_atac)):
        if matrix is None:
            continue
        _finite_matrix(matrix, name)
        if np.min(matrix) < -1e-5:
            raise ValueError(f"{name} contains negative synthetic log1p values")
    if x_atac is not None and len(x_rna) != len(x_atac):
        raise ValueError("RNA and ATAC cell axes differ")
    theta_true = np.asarray(theta_true)
    if (theta_true.shape != (len(x_rna),) or not np.isfinite(theta_true).all() or
            np.any(theta_true < 0) or np.any(theta_true > 2 * math.pi + 1e-4)):
        raise ValueError("theta_true must be a cell-aligned vector in [0, 2*pi]")
    sample_zt = np.asarray(sample_zt)
    if (sample_zt.ndim != 1 or not np.isfinite(sample_zt).all() or
            not np.isin(np.round(sample_zt, 4), SAMPLE_ZT_HOURS).all()):
        raise ValueError("sample_zt contains invalid synthetic collection times")


# Dataset


class CircadianDataset(Dataset):
    """RNA with optional ATAC and cell-aligned metadata. Missing phase truth is -1."""

    def __init__(
            self,
            x_rna:         np.ndarray | sp.spmatrix,
            x_atac:        np.ndarray | sp.spmatrix | None,
            cell_type_ids: np.ndarray,
            condition_ids: np.ndarray,
            sample_ids:    np.ndarray,
            sample_zt:     np.ndarray,
            theta_true:    Optional[np.ndarray] = None,
            x_rna_raw:     Optional[np.ndarray] = None,
            x_atac_raw:    Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        _finite_matrix(x_rna, "x_rna")
        n_cells = x_rna.shape[0]
        if x_atac is not None:
            _finite_matrix(x_atac, "x_atac")
            if x_atac.shape[0] != n_cells:
                raise ValueError("RNA and ATAC cell axes differ")
        cell_type_ids = _integer_vector(cell_type_ids, "cell_type_ids", n_cells)
        condition_ids = _integer_vector(condition_ids, "condition_ids", n_cells)
        sample_ids = _integer_vector(sample_ids, "sample_ids", n_cells)
        sample_zt = np.asarray(sample_zt)
        if sample_zt.shape != (n_cells,) or not np.isfinite(sample_zt).all():
            raise ValueError("sample_zt must be finite and cell aligned")
        if theta_true is not None:
            theta_true = np.asarray(theta_true)
            if theta_true.shape != (n_cells,) or not np.isfinite(theta_true).all():
                raise ValueError("theta_true must be finite and cell aligned")
        for raw, processed in ((x_rna_raw, x_rna), (x_atac_raw, x_atac)):
            if raw is not None and (processed is None or raw.shape != processed.shape):
                raise ValueError("Raw and processed modality axes differ")

        self.x_rna  = self._to_tensor(x_rna)
        self.has_atac = x_atac is not None
        # A zero-column batch field keeps collation stable without imputing ATAC.
        self.x_atac = (self._to_tensor(x_atac) if self.has_atac
                       else torch.empty((n_cells, 0), dtype=torch.float32))
        n_cells     = len(self.x_rna)

        assert len(self.x_atac) == n_cells,\
            "RNA and ATAC cell counts differ"
        assert len(sample_zt) == n_cells,\
            (f"sample_zt length {len(sample_zt)} "
             f"differs from the cell count {n_cells}, "
             f"broadcast sample times with _broadcast_sample_zt() first")

        self.cell_type_ids = torch.from_numpy(
            cell_type_ids.astype(np.int64))
        self.condition_ids = torch.from_numpy(
            condition_ids.astype(np.int64))
        self.sample_ids    = torch.from_numpy(
            sample_ids.astype(np.int64))
        self.sample_zt     = torch.from_numpy(
            sample_zt.astype(np.float32))

        if theta_true is not None:
            self.theta_true = torch.from_numpy(
                theta_true.astype(np.float32))
        else:
            self.theta_true = torch.full(
                (n_cells,), -1.0,
                dtype=torch.float32)

        self.x_rna_raw  = x_rna_raw   # np.ndarray | None
        self.x_atac_raw = x_atac_raw


        self.ct_labels = self.cell_type_ids

        logger.info(
            "CircadianDataset: %d cells | "
            "rna_dim=%d | ga_dim=%d | "
            "zt_labeled=%d | "
            "has_theta_true=%s",
            n_cells,
            self.x_rna.shape[1],
            self.x_atac.shape[1],
            int((self.sample_zt >= 0).sum()),
            theta_true is not None,
        )

    @staticmethod
    def _to_tensor(
            mat: np.ndarray | sp.spmatrix,
    ) -> torch.Tensor:
        if sp.issparse(mat):
            mat = mat.toarray()
        return torch.from_numpy(
            mat.astype(np.float32))

    def __len__(self) -> int:
        return len(self.x_rna)

    def __getitem__(self, idx: int) -> dict:
        """Return one cell, keeping sample time aligned under torch Subset."""
        return {
            "x_rna"       : self.x_rna[idx],
            "x_atac"      : self.x_atac[idx],
            "cell_type_id": self.cell_type_ids[idx],
            "condition_id": self.condition_ids[idx],
            "sample_id"   : self.sample_ids[idx],
            "sample_zt"   : self.sample_zt[idx],
            "theta_true"  : self.theta_true[idx],
        }


def build_dataloader(
        dataset:     Dataset,
        batch_size:  int,
        shuffle:     bool = True,
        num_workers: int  = 4,
        pin_memory:  bool = True,
        drop_last:   bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        drop_last   = drop_last,
    )


def load_synthetic_data_full(
        data_dir: str,
        *,
        use_atac: bool = True,
) -> CircadianDataset:
    """Load all synthetic cells without splitting. Sample IDs index the sample-level ZT vector."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}\n"
            "Provide a registered array input directory; see the Stage1 input contract.")

    x_rna         = _load_npy(data_dir, "x_rna.npy")
    x_atac        = _load_npy(data_dir, "x_atac.npy") if use_atac else None
    theta_true    = _load_npy(data_dir, "theta_true.npy")
    ct_labels     = _load_npy(data_dir, "ct_labels.npy")
    condition_ids = _load_npy(
        data_dir, "condition_ids.npy",
        required=False)
    sample_ids    = _load_npy(
        data_dir, "sample_ids.npy")
    sample_zt_arr = _load_npy(
        data_dir, "sample_zt.npy")

    if condition_ids is None:
        condition_ids = np.zeros(
            len(x_rna), dtype=np.int64)

    x_rna_raw  = _load_npy(
        data_dir, "x_rna_raw.npy",
        required=False)
    x_atac_raw = _load_npy(
        data_dir, "x_atac_raw.npy",
        required=False) if use_atac else None

    if x_rna_raw is not None:
        logger.info(
            "x_rna_raw loaded: "
            "shape=%s dtype=%s",
            x_rna_raw.shape,
            x_rna_raw.dtype)
    else:
        logger.warning(
            "x_rna_raw.npy is absent, "
            "raw-count export will remain unavailable")


    _validate_synthetic(
        x_rna, x_atac,
        theta_true, sample_zt_arr)


    cell_zt = _broadcast_sample_zt(
        sample_ids, sample_zt_arr)

    logger.info(
        "Synthetic data: %d cells | "
        "rna_dim=%d | ga_dim=%d | "
        "n_samples=%d | sample_zt=%s",
        len(x_rna),
        x_rna.shape[1],
        x_atac.shape[1] if x_atac is not None else 0,
        len(sample_zt_arr),
        sample_zt_arr.tolist(),
    )

    return CircadianDataset(
        x_rna         = x_rna,
        x_atac        = x_atac,
        cell_type_ids = ct_labels,
        condition_ids = condition_ids,
        sample_ids    = sample_ids,
        sample_zt     = cell_zt,
        theta_true    = theta_true,
        x_rna_raw     = x_rna_raw,
        x_atac_raw    = x_atac_raw,
    )
