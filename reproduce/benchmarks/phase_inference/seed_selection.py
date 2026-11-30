"""Select a seed block from nonnegative RNA counts, using training cells only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse


_ALIASES = {"mouse": {"hist1h1c": "h1f2", "ccrn4l": "noct", "bmal1": "arntl"}}


def canonical_symbol(gene: str, species: str = "mouse") -> str:
    key = str(gene).strip().casefold()
    return _ALIASES.get(species, {}).get(key, key)


def load_candidates(path: str | Path | None = None, species: str = "mouse") -> pd.DataFrame:
    if path is None:
        if species != "mouse":
            raise ValueError("Automatic selection requires a species-matched candidate TSV; the default list is mouse liver only")
        path = Path(__file__).with_name("resources") / "mouse_liver_rhythmic_genes.tsv"
    candidates = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "gene" not in candidates or len(candidates) == 0:
        raise ValueError("Candidate TSV must contain a nonempty gene column")
    keys = candidates["gene"].map(lambda name: canonical_symbol(name, species))
    if (keys == "").any() or keys.duplicated().any():
        raise ValueError("Candidate gene symbols must be nonempty and unique after alias matching")
    return candidates


def seed_diagnostics(
    counts, gene_names: Sequence[str], train_mask: np.ndarray,
    candidates: pd.DataFrame, *, species: str = "mouse",
    eligible_genes: set[str] | None = None,
) -> pd.DataFrame:
    names = list(gene_names)
    mask = np.asarray(train_mask)
    if mask.dtype != np.bool_ or mask.shape != (counts.shape[0],) or not mask.any():
        raise ValueError("train_mask must be a nonempty boolean mask aligned to cells")
    if counts.ndim != 2 or counts.shape[1] != len(names):
        raise ValueError("RNA counts and gene axis are not aligned")
    keys = [canonical_symbol(name, species) for name in names]
    if len(set(keys)) != len(keys):
        raise ValueError("Aggregate duplicate or aliased gene symbols before seed selection")
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Seed detection requires finite nonnegative RNA counts, not scaled targets")
    index = {key: column for column, key in enumerate(keys)}
    frame = candidates.copy().reset_index(drop=True)
    frame["matched_gene"] = [names[index[key]] if key in index else ""
                             for key in frame["gene"].map(lambda name: canonical_symbol(name, species))]
    columns = [index[canonical_symbol(name, species)] for name in frame["matched_gene"] if name]
    train = counts[mask][:, columns]
    detected = np.asarray((train > 0).sum(axis=0)).ravel()
    mean = np.asarray(train.mean(axis=0)).ravel()
    statistics = {column: (int(n), float(m)) for column, n, m in zip(columns, detected, mean)}
    frame["train_detected_cells"] = [statistics[index[canonical_symbol(name, species)]][0]
                                      if name else 0 for name in frame["matched_gene"]]
    frame["train_detection_fraction"] = frame["train_detected_cells"] / int(mask.sum())
    frame["train_mean_count"] = [statistics[index[canonical_symbol(name, species)]][1]
                                  if name else np.nan for name in frame["matched_gene"]]
    frame["eligible"] = [bool(name) and (eligible_genes is None or name in eligible_genes)
                          for name in frame["matched_gene"]]
    return frame


def filter_diagnostics(
    diagnostics: pd.DataFrame, min_detection_fraction: float = 0.01,
    min_mean_count: float = 0.0,
) -> pd.DataFrame:
    if not np.isfinite(min_detection_fraction) or not 0 <= min_detection_fraction <= 1:
        raise ValueError("min_detection_fraction must be in [0, 1]")
    if not np.isfinite(min_mean_count) or min_mean_count < 0:
        raise ValueError("min_mean_count must be finite and nonnegative")
    frame = diagnostics.copy()
    matched = frame["matched_gene"] != ""
    detected = (frame["train_detected_cells"] > 0) & (frame["train_detection_fraction"] >= min_detection_fraction)
    expressed = frame["train_mean_count"] >= min_mean_count
    frame["retained"] = matched & frame["eligible"] & detected & expressed
    frame["reason"] = np.select(
        [~matched, ~frame["eligible"], ~detected, ~expressed],
        ["absent_from_rna", "missing_feature_support", "below_detection_threshold", "below_mean_count_threshold"],
        default="retained",
    )
    return frame


def select_seed_genes(
    counts, gene_names: Sequence[str], train_mask: np.ndarray, *,
    forced_genes: Sequence[str], force_core_genes: bool = True,
    candidate_path: str | Path | None = None, species: str = "mouse",
    min_detection_fraction: float = 0.01, min_mean_count: float = 0.0,
    eligible_genes: set[str] | None = None,
) -> tuple[list[str], pd.DataFrame, dict]:
    if force_core_genes:
        genes = list(forced_genes)
        if not genes or len(set(genes)) != len(genes):
            raise ValueError("Forced seed genes must be nonempty and unique")
        missing = [gene for gene in genes if gene not in gene_names
                   or (eligible_genes is not None and gene not in eligible_genes)]
        if missing:
            raise ValueError(f"Forced seeds lack RNA or feature support: {missing}")
        candidates = pd.DataFrame({"gene": genes})
        diagnostics = seed_diagnostics(counts, gene_names, train_mask, candidates, species=species,
                                       eligible_genes=eligible_genes)
        diagnostics["retained"] = True
        diagnostics["reason"] = "forced_core_gene"
    else:
        candidates = load_candidates(candidate_path, species)
        diagnostics = filter_diagnostics(
            seed_diagnostics(counts, gene_names, train_mask, candidates, species=species,
                             eligible_genes=eligible_genes), min_detection_fraction, min_mean_count)
        genes = diagnostics.loc[diagnostics["retained"], "matched_gene"].tolist()
        if not genes:
            raise ValueError("No candidates pass seed selection; inspect the threshold scan before preparing inputs")
    candidate_hash = hashlib.sha256(candidates.to_csv(sep="\t", index=False).encode()).hexdigest()
    contract = {
        "schema_version": "1.0", "species": species,
        "mode": "forced_core" if force_core_genes else "expression_filtered",
        "selected_genes": genes, "n_marker": len(genes),
        "train_cells": int(np.asarray(train_mask).sum()),
        "train_mask_sha256": hashlib.sha256(np.asarray(train_mask, dtype=np.bool_).tobytes()).hexdigest(),
        "min_detection_fraction": None if force_core_genes else min_detection_fraction,
        "min_mean_count": None if force_core_genes else min_mean_count,
        "candidate_count": len(candidates), "candidate_table_sha256": candidate_hash,
        "expression_measure": "fraction of training cells with raw RNA count > 0",
        "reported_phases_used_as_priors": False,
    }
    return genes, diagnostics, contract


def apply_seed_contract(model_config, data_dir: str | Path) -> dict | None:
    path = Path(data_dir) / "seed_selection.json"
    if not path.is_file():
        return None
    contract = json.loads(path.read_text(encoding="utf-8"))
    genes = contract["selected_genes"]
    names = (path.parent / "gene_names.txt").read_text(encoding="utf-8").splitlines()
    if not genes or len(set(genes)) != len(genes) or names[:len(genes)] != genes:
        raise ValueError("Seed contract does not match the ordered feature axis")
    if contract["species"] != model_config.species or contract["n_marker"] != len(genes):
        raise ValueError("Seed contract species or marker count mismatch")
    n_hvg = int(contract["n_hvg"])
    if n_hvg < 0 or len(names) != len(genes) + n_hvg:
        raise ValueError("Seed contract feature dimensions do not match gene_names.txt")
    marker_path = path.parent / "n_marker.npy"
    if marker_path.is_file() and np.load(marker_path, allow_pickle=False).item() != len(genes):
        raise ValueError("n_marker.npy disagrees with the seed contract")
    model_config.anchor_genes_override = list(genes)
    model_config.n_hvg_override = n_hvg
    return contract


def validate_seed_training_split(contract: dict | None, train_indices, n_cells: int) -> None:
    if contract is None:
        return
    mask = np.zeros(n_cells, dtype=np.bool_)
    mask[np.asarray(train_indices, dtype=np.int64)] = True
    if hashlib.sha256(mask.tobytes()).hexdigest() != contract["train_mask_sha256"]:
        raise ValueError("Training split differs from the split used for seed selection")
