"""Strict JSON configuration contract for candidate skeleton construction."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ALLOWED_PROVIDERS = {"motif_scan", "tf_peak_matrix", "tf_gene_matrix"}


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if not isinstance(mapping, dict):
        raise ValueError(f"{context} must be an object")
    if key not in mapping:
        raise ValueError(f"{context} is missing required field {key!r}")
    return mapping[key]


def _path(value: Any, *, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("paths must be non-empty strings")
    candidate = Path(value)
    return candidate if candidate.is_absolute() else (base / candidate).resolve()


@dataclass(frozen=True)
class SkeletonConfig:
    """Validated configuration with all paths resolved against the JSON file."""

    path: Path
    raw: dict[str, Any]
    run_id: str
    output_dir: Path
    provider: str
    peaks_csv: Path
    gene_names: Path
    peak_gene_map: Path
    h5ad: Path
    raw_h5: Path
    metadata_csv: Path
    tf_catalog: Path
    tss_bed: Path | None
    palette: Path

    @property
    def base_dir(self) -> Path:
        return self.path.parent

    def prior_path(self, key: str) -> Path:
        return _path(_require(self.raw["prior"], key, "prior"), base=self.base_dir)


def load_config(path: str | Path) -> SkeletonConfig:
    """Load a JSON configuration and reject ambiguous or unsafe values."""

    config_path = Path(path).resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("configuration must be an object")
    if raw.get("schema_version") != "1.0":
        raise ValueError("schema_version must be '1.0'")
    run_id = _require(raw, "run_id", "root")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    run_id = run_id.strip()
    base = config_path.parent
    axes = _require(raw, "axes", "root")
    cohort = _require(raw, "cohort", "root")
    prior = _require(raw, "prior", "root")
    candidate = _require(raw, "candidate", "root")
    for name, section in (("axes", axes), ("cohort", cohort), ("prior", prior),
                          ("candidate", candidate), ("tf_catalog", _require(raw, "tf_catalog", "root"))):
        if not isinstance(section, dict):
            raise ValueError(f"{name} must be an object")
    provider = str(_require(prior, "provider", "prior"))
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"prior.provider must be one of {sorted(ALLOWED_PROVIDERS)}")
    if candidate.get("accessibility_mode") != "support_only":
        raise ValueError("candidate.accessibility_mode must be 'support_only'")
    if candidate.get("allow_self_loops", False) is not False:
        raise ValueError("self loops are frozen off for the current CircaGRN contract")
    top_k = candidate.get("top_k_per_target", 20)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("candidate.top_k_per_target must be a positive integer")
    if provider == "motif_scan":
        scanner = prior.get("scanner", {})
        if not isinstance(scanner, dict):
            raise ValueError("prior.scanner must be an object")
        for key, default in (("motifs_per_chunk", 1), ("retries", 3)):
            value = scanner.get(key, default)
            if type(value) is not int or value < 1:
                raise ValueError(f"prior.scanner.{key} must be a positive integer")
        for key, default in (("prescan_pvalue", 1e-3), ("site_pvalue", 1e-4), ("logp_cap", 50.0)):
            value = scanner.get(key, default)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"prior.scanner.{key} must be a finite positive number")
        if not scanner.get("site_pvalue", 1e-4) <= scanner.get("prescan_pvalue", 1e-3) <= 1:
            raise ValueError("scanner thresholds must satisfy 0 < site_pvalue <= prescan_pvalue <= 1")
    return SkeletonConfig(
        path=config_path,
        raw=raw,
        run_id=run_id,
        output_dir=_path(_require(raw, "output_dir", "root"), base=base),
        provider=provider,
        peaks_csv=_path(_require(axes, "peaks_csv", "axes"), base=base),
        gene_names=_path(_require(axes, "gene_names", "axes"), base=base),
        peak_gene_map=_path(_require(axes, "peak_gene_map", "axes"), base=base),
        h5ad=_path(_require(cohort, "h5ad", "cohort"), base=base),
        raw_h5=_path(_require(cohort, "raw_h5", "cohort"), base=base),
        metadata_csv=_path(_require(cohort, "metadata_csv", "cohort"), base=base),
        tf_catalog=_path(_require(raw["tf_catalog"], "path", "tf_catalog"), base=base),
        tss_bed=(
            _path(axes["tss_bed"], base=base) if axes.get("tss_bed") is not None else None
        ),
        palette=_path(_require(raw, "palette", "root"), base=base),
    )
