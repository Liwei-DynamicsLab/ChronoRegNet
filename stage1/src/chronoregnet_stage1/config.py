"""ClockVAE model, training, species and immutable plotting configuration."""

from __future__ import annotations
import math
import torch
from dataclasses import dataclass, field
from typing import List, Optional


PALETTE = {

    "C1": "#FB5A3E",
    "C2": "#FBB03B",
    "C3": "#6EB17E",
    "C4": "#038584",
    "C5": "#385581",
    "C6": "#6dbac6",
    "C7": "#dac190",
    "C8": "#c9052c",
    # Benchmark boxplot colors sampled from the approved reference figure
    "benchmark_box_blue": "#1E74B0",
    "benchmark_box_orange": "#F97C0E",
    "benchmark_box_purple": "#9165B9",

    "gray_dark":  "#5C5C5C",
    "gray_light": "#E8E8E8",

    "ZT0":  "#fed789",
    "ZT4":  "#023743",
    "ZT8":  "#72874e",
    "ZT12": "#476f84",
    "ZT16": "#a4bed5",
    "ZT20": "#453947",
}

BENCHMARK_METHOD_COLORS = {
    "ClockVAE": PALETTE["C1"],
    "Tempo": PALETTE["C5"],
    "Cyclum": PALETTE["C3"],
    "CYCLOPS": PALETTE["C4"],
}

# Semantic roles used by cross-stage quantitative figures.  These roles only
# reuse immutable entries from PALETTE; they do not introduce a second palette.
SEMANTIC_COLORS = {
    "pass": PALETTE["C3"],
    "warning": PALETTE["C2"],
    "fail": PALETTE["C1"],
    "ground_truth": PALETTE["C2"],
    "inferred": PALETTE["C5"],
    "control": "#E8E8E8",
    "activation": PALETTE["C1"],
    "repression": PALETTE["C5"],
    "neutral": PALETTE["gray_dark"],
}


MODALITY_COLORS = {
    "RNA"  : "#93c8c0",
    "ATAC" : "#1c3c63",
    "Prior": "#d3d5d4",
}

ZT_HOURS  = [0, 4, 8, 12, 16, 20]
ZT_COLORS = [PALETTE[f"ZT{h}"] for h in ZT_HOURS]


def get_ct_colors(n: int) -> List[str]:
    """Return up to eight cell-type colors from the registered palette."""
    keys = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]
    if n > len(keys):
        raise ValueError(f"At most {len(keys)} cell-type colors are supported")
    return [PALETTE[k] for k in keys[:n]]


LOG_KAPPA_MAX = 2.5
KAPPA_MAX     = math.exp(LOG_KAPPA_MAX)
PRIOR_KAPPA   = 0.20


ANCHOR_GENES_MOUSE = [
    "Arntl", "Clock",
    "Per1",  "Per2",  "Per3",
    "Nr1d1", "Nr1d2", "Npas2",
    "Dbp",   "Tef",   "Hlf",   "Nfil3",
    "Wee1",  "Cdkn1a",
    "Por",   "Slc16a1", "Usp2",  "Tsc22d3",
    "Fmo2",  "Tspan4",  "Leo1",
    "Stk35", "Lonrf3",  "Gramd4",
    "Coq10b","Dtx4",    "Mmp14",
]

ANCHOR_GENES_HUMAN = [
    "ARNTL", "CLOCK",
    "PER1",  "PER2",  "PER3",
    "NR1D1", "NR1D2", "NPAS2",
    "DBP",   "TEF",   "HLF",   "NFIL3",
    "WEE1",  "CDKN1A",
    "POR",   "SLC16A1", "USP2",  "TSC22D3",
    "FMO2",  "TSPAN4",  "LEO1",
    "STK35", "LONRF3",  "GRAMD4",
    "COQ10B","DTX4",    "MMP14",
]


ANCHOR_PEAK_HOURS_MOUSE: dict[str, float] = {
    "Arntl":   0.0,  "Clock":    0.0,
    "Per1":    6.0,  "Per2":     6.0,  "Per3":    6.0,
    "Nr1d1":  10.0,  "Nr1d2":   10.0,  "Npas2":   0.0,
    "Dbp":    10.0,  "Tef":     10.0,  "Hlf":    10.0,
    "Nfil3":  22.0,  "Wee1":    18.0,  "Cdkn1a": 18.0,
    "Por":    12.0,  "Slc16a1": 12.0,  "Usp2":   12.0,
    "Tsc22d3": 8.0,  "Fmo2":     8.0,  "Tspan4":  8.0,
    "Leo1":    8.0,  "Stk35":    8.0,  "Lonrf3":  8.0,
    "Gramd4":  8.0,  "Coq10b":   8.0,  "Dtx4":    8.0,
    "Mmp14":   8.0,
}

ANCHOR_PEAK_HOURS_HUMAN: dict[str, float] = {
    "ARNTL":   0.0,  "CLOCK":    0.0,
    "PER1":    6.0,  "PER2":     6.0,  "PER3":    6.0,
    "NR1D1":  10.0,  "NR1D2":   10.0,  "NPAS2":   0.0,
    "DBP":    10.0,  "TEF":     10.0,  "HLF":    10.0,
    "NFIL3":  22.0,  "WEE1":    18.0,  "CDKN1A": 18.0,
    "POR":    12.0,  "SLC16A1": 12.0,  "USP2":   12.0,
    "TSC22D3": 8.0,  "FMO2":     8.0,  "TSPAN4":  8.0,
    "LEO1":    8.0,  "STK35":    8.0,  "LONRF3":  8.0,
    "GRAMD4":  8.0,  "COQ10B":   8.0,  "DTX4":    8.0,
    "MMP14":   8.0,
}


SPECIES_CONFIG: dict[str, dict] = {
    "mouse": {
        "anchor_genes":  ANCHOR_GENES_MOUSE,
        "peak_hours":    ANCHOR_PEAK_HOURS_MOUSE,
        "period":        24.0,
        "n_celltypes":   4,
        "n_hvg":         1973,
        "n_marker":      len(ANCHOR_GENES_MOUSE),
    },
    "human": {
        "anchor_genes":  ANCHOR_GENES_HUMAN,
        "peak_hours":    ANCHOR_PEAK_HOURS_HUMAN,
        "period":        24.0,
        "n_celltypes":   4,
        "n_hvg":         2000,
        "n_marker":      len(ANCHOR_GENES_HUMAN),
    },
}


@dataclass
class ModelConfig:
    """Model dimensions and species-specific feature metadata."""

    species:      str        = "mouse"
    hidden_dims:  List[int]  = field(
        default_factory=lambda: [512, 256, 128]
    )
    dropout:      float      = 0.15
    ct_embed_dim: int        = 16
    cond_embed_dim: int      = 8
    n_celltypes_override: Optional[int] = None

    @property
    def encoder_hidden(self) -> List[int]:
        """Compatibility alias for encoder widths."""
        return self.hidden_dims

    @property
    def decoder_hidden(self) -> List[int]:
        """Compatibility alias for decoder widths."""
        return list(reversed(self.hidden_dims))

    @property
    def latent_dim(self) -> int:
        """The latent variable is one circular phase coordinate."""
        return 1


    @property
    def n_marker(self) -> int:
        return SPECIES_CONFIG[self.species]["n_marker"]

    @property
    def n_hvg(self) -> int:
        return SPECIES_CONFIG[self.species]["n_hvg"]

    @property
    def rna_dim(self) -> int:
        """Number of selected RNA features, including anchor genes."""
        return self.n_hvg + self.n_marker

    @property
    def ga_dim(self) -> int:
        """Number of selected gene-activity features."""
        return self.n_hvg + self.n_marker

    @property
    def decoder_hidden_dims(self) -> List[int]:
        """Return decoder widths in reverse encoder order."""
        return list(reversed(self.hidden_dims))

    @property
    def n_celltypes(self) -> int:
        if self.n_celltypes_override is not None:
            return int(self.n_celltypes_override)
        return SPECIES_CONFIG[self.species]["n_celltypes"]

    @property
    def anchor_genes(self) -> List[str]:
        return SPECIES_CONFIG[self.species]["anchor_genes"]

    @property
    def anchor_peak_hours(self) -> dict[str, float]:
        return SPECIES_CONFIG[self.species]["peak_hours"]

    @property
    def device(self) -> torch.device:
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )


@dataclass
class TrainConfig:
    """Training defaults; executed experiment configurations take precedence."""

    species: str = "mouse"


    lambda_rna:   float = 1.0
    lambda_atac:  float = 0.4
    lambda_kl:    float = 0.10
    lambda_anch:  float = 0.1
    lambda_reg:  float = 0.3
    lambda_cons:  float = 0.15
    lambda_unif:  float = 0.0001
    lambda_clock: float = 0.0
    kappa_zt:     float = 0.0
    kl_free_bits: float = 0.3


    kl_warmup_epochs: int = 30
    kl_warmup_type:   str = "cosine"   # "cosine" | "linear"


    max_epochs:   int   = 150
    patience:     int   = 12
    batch_size:   int   = 128
    lr:           float = 1e-4
    weight_decay: float = 0.0
    scheduler_gamma: float = 0.998
    eval_every:      int   = 2


    val_ratio:    float = 0.5
    num_workers:  int   = 0
    modality_dropout: float = 0.10


    use_rna         : bool  = True
    use_atac        : bool  = True
    use_poe         : bool  = True
    preset_val_idx  : str   = ""


    data_dir:        str = "data/synthetic_stage1"
    log_dir:         str = "logs/clockvae"
    checkpoint_dir:  str = "checkpoints/clockvae"
    result_dir:      str = "results/clockvae"

    @property
    def best_ckpt_path(self) -> str:
        return f"{self.checkpoint_dir}/best_model.pt"

    @property
    def warmup_epochs(self) -> int:
        return self.kl_warmup_epochs


def get_model_config(species: str = "mouse",
                     **overrides) -> ModelConfig:

    if species not in SPECIES_CONFIG:
        raise ValueError(
            f"Unknown species: '{species}',"
            f"supported: {list(SPECIES_CONFIG.keys())}"
        )
    cfg = ModelConfig(species=species)
    for key, val in overrides.items():
        if not hasattr(cfg, key):
            raise TypeError(f"Unknown ModelConfig field: '{key}'")
        setattr(cfg, key, val)
    return cfg


def get_train_config(species: str = "mouse",
                     **overrides) -> TrainConfig:

    if species not in SPECIES_CONFIG:
        raise ValueError(
            f"Unknown species: '{species}',"
            f"supported: {list(SPECIES_CONFIG.keys())}"
        )
    cfg = TrainConfig(species=species)
    for key, val in overrides.items():
        if not hasattr(cfg, key):
            raise TypeError(f"Unknown TrainConfig field: '{key}'")
        setattr(cfg, key, val)
    return cfg


def configure_phase_supervision(
        train_cfg: TrainConfig,
        *,
        data_mode: str,
        lambda_reg: float | None = None,
        lambda_anch: float | None = None,
        kappa_zt: float | None = None,
        allow_per_cell_sample_zt: bool = False,
) -> dict[str, object]:
    """Apply and audit the sample-time supervision contract.

    ``sample_zt`` is a per-cell target only for data where the supplied label
    is intended to represent each cell's phase.  In ordinary time-stratified
    biological samples it is a collection-time label shared by many cells.
    Applying ``direct_zt_loss`` to that label can create artificial phase
    clusters, so real-data runs must disable it or explicitly opt in.

    The group-mean anchor has effective strength
    ``lambda_anch * kappa_zt``.  A positive ``lambda_anch`` with
    ``kappa_zt == 0`` is therefore inactive and is reported as such.
    """
    if data_mode not in {"synthetic", "real"}:
        raise ValueError("data_mode must be 'synthetic' or 'real'")

    overrides = {
        "lambda_reg": lambda_reg,
        "lambda_anch": lambda_anch,
        "kappa_zt": kappa_zt,
    }
    for field_name, value in overrides.items():
        if value is None:
            continue
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{field_name} must be finite and non-negative")
        setattr(train_cfg, field_name, value)

    lambda_reg_value = float(train_cfg.lambda_reg)
    lambda_anchor_value = float(train_cfg.lambda_anch)
    kappa_value = float(train_cfg.kappa_zt)
    for field_name, value in (
            ("lambda_reg", lambda_reg_value),
            ("lambda_anch", lambda_anchor_value),
            ("kappa_zt", kappa_value)):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{field_name} must be finite and non-negative")

    if (data_mode == "real" and lambda_reg_value > 0.0
            and not allow_per_cell_sample_zt):
        raise ValueError(
            "Real-data sample_zt is sample-level collection time, not "
            "single-cell phase ground truth. Set --lambda_reg 0, or pass "
            "--allow_per_cell_sample_zt only when per-cell supervision is "
            "scientifically justified.")

    effective_anchor = lambda_anchor_value * kappa_value
    warnings: list[str] = []
    if lambda_anchor_value > 0.0 and kappa_value == 0.0:
        warnings.append(
            "lambda_anch is positive but kappa_zt is zero; the group-mean "
            "sample-ZT anchor contributes exactly zero loss.")
    if data_mode == "real" and lambda_reg_value > 0.0:
        warnings.append(
            "Per-cell regression to sample collection time is active and may "
            "artificially cluster inferred phases around sampled ZT values.")

    if lambda_reg_value > 0.0:
        mode = "per_cell_direct"
    elif effective_anchor > 0.0:
        mode = "group_mean_only"
    else:
        mode = "label_free"

    return {
        "data_mode": data_mode,
        "mode": mode,
        "lambda_reg": lambda_reg_value,
        "lambda_anch": lambda_anchor_value,
        "kappa_zt": kappa_value,
        "effective_group_anchor_strength": effective_anchor,
        "allow_per_cell_sample_zt": bool(allow_per_cell_sample_zt),
        "warnings": warnings,
    }

CT_COLORS = get_ct_colors(4)


MODALITY_ABLATION_ARMS = (
    {
        "key": "rna_only",
        "display_name": "RNA only",
        "use_rna": True,
        "use_atac": False,
        "use_poe": False,
    },
    {
        "key": "atac_only",
        "display_name": "ATAC only",
        "use_rna": False,
        "use_atac": True,
        "use_poe": False,
    },
    {
        "key": "rna_atac_concat",
        "display_name": "RNA + ATAC (late concatenation)",
        "use_rna": True,
        "use_atac": True,
        "use_poe": False,
    },
    {
        "key": "rna_atac_poe",
        "display_name": "RNA + ATAC (PoE)",
        "use_rna": True,
        "use_atac": True,
        "use_poe": True,
    },
)


def enforce_modality_loss_contract(
        train_cfg: "TrainConfig",
) -> None:
    """Apply the loss terms that are defined for a selected modality arm.

    The sample-ZT phase supervision terms (``lambda_reg`` and
    ``lambda_anch``) remain identical across all valid arms.  The consistency
    term is meaningful only when both modality encoders are present.
    """
    if not train_cfg.use_rna and not train_cfg.use_atac:
        raise ValueError("At least one modality must be enabled")
    if train_cfg.use_poe and not (
            train_cfg.use_rna and train_cfg.use_atac):
        raise ValueError("PoE requires both RNA and ATAC")

    if not train_cfg.use_rna:
        train_cfg.lambda_rna = 0.0
    if not train_cfg.use_atac:
        train_cfg.lambda_atac = 0.0
    if not (train_cfg.use_rna and train_cfg.use_atac):
        train_cfg.lambda_cons = 0.0

def apply_ablation_env(
        train_cfg: "TrainConfig",
        model_cfg: "ModelConfig | None" = None,
) -> None:
    """Apply the existing ABLATION_* overrides and enforce modality losses."""
    import os
    import logging

    _log = logging.getLogger(__name__)

    changed: list[str] = []


    lam = os.environ.get(
        "ABLATION_LAMBDA_ATAC")
    if lam is not None:
        train_cfg.lambda_atac = float(lam)
        changed.append(
            f"lambda_atac={lam}")


    rd = os.environ.get(
        "ABLATION_RESULT_DIR")
    if rd is not None:
        train_cfg.result_dir = rd
        train_cfg.data_dir   = rd
        changed.append(
            f"result_dir={rd}")

    ck = os.environ.get(
        "ABLATION_CKPT_DIR")
    if ck is not None:
        train_cfg.checkpoint_dir = ck
        changed.append(
            f"checkpoint_dir={ck}")

    ld = os.environ.get(
        "ABLATION_LOG_DIR")
    if ld is not None:
        train_cfg.log_dir = ld
        changed.append(
            f"log_dir={ld}")


    use_rna = os.environ.get(
        "ABLATION_USE_RNA")
    if use_rna is not None:
        train_cfg.use_rna = (
            use_rna == "1")
        changed.append(
            f"use_rna={train_cfg.use_rna}")

    use_atac = os.environ.get(
        "ABLATION_USE_ATAC")
    if use_atac is not None:
        train_cfg.use_atac = (
            use_atac == "1")
        changed.append(
            f"use_atac={train_cfg.use_atac}")

    use_poe = os.environ.get(
        "ABLATION_USE_POE")
    if use_poe is not None:
        train_cfg.use_poe = (
            use_poe == "1")
        changed.append(
            f"use_poe={train_cfg.use_poe}")

    modality_dropout = os.environ.get(
        "ABLATION_MODALITY_DROPOUT")
    if modality_dropout is not None:
        value = float(modality_dropout)
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                "ABLATION_MODALITY_DROPOUT must be in [0, 1]")
        train_cfg.modality_dropout = value
        changed.append(
            f"modality_dropout={value}")


    val_idx = os.environ.get(
        "ABLATION_VAL_IDX")
    if val_idx is not None:
        train_cfg.preset_val_idx = val_idx
        changed.append(
            f"preset_val_idx={val_idx}")


    if changed:
        _log.info(
            "[Ablation] overrides: %s",
            " | ".join(changed))
    else:
        _log.debug(
            "[Ablation] No environment overrides; "
            "using defaults")


if __name__ == "__main__":
    cfg_m = get_model_config("mouse")
    assert cfg_m.rna_dim == 1973 + len(ANCHOR_GENES_MOUSE)
    assert cfg_m.decoder_hidden_dims == [128, 256, 512]
    assert cfg_m.n_celltypes == 4
    assert len(cfg_m.anchor_genes) == len(ANCHOR_GENES_MOUSE)

    cfg_h = get_model_config("human")
    assert cfg_h.n_hvg == 2000
    assert cfg_h.rna_dim == 2000 + len(ANCHOR_GENES_HUMAN)


    cfg_c = get_model_config("mouse", dropout=0.1)
    assert cfg_c.dropout == 0.1

    cfg_t = get_train_config("mouse")
    assert cfg_t.best_ckpt_path == "checkpoints/clockvae/best_model.pt"
    assert cfg_t.warmup_epochs == cfg_t.kl_warmup_epochs

    try:
        get_model_config("mouse", unknown=99)
        assert False
    except TypeError:
        pass

    try:
        get_model_config("dog")
        assert False
    except ValueError:
        pass

    ct_colors = get_ct_colors(4)
    assert len(ct_colors) == 4
    assert len(ZT_COLORS) == 6


    cfg_t2 = get_train_config("mouse")
    assert cfg_t2.use_rna   == True
    assert cfg_t2.use_atac  == True
    assert cfg_t2.use_poe   == True
    assert cfg_t2.preset_val_idx == ""


    assert cfg_m.encoder_hidden == [512, 256, 128]
    assert cfg_m.decoder_hidden == [128, 256, 512]
    assert cfg_m.latent_dim     == 1


    import os
    os.environ["ABLATION_USE_RNA"]  = "0"
    os.environ["ABLATION_USE_ATAC"] = "1"
    os.environ["ABLATION_USE_POE"]  = "0"
    os.environ["ABLATION_LAMBDA_ATAC"] = "0.5"
    test_cfg = get_train_config("mouse")
    apply_ablation_env(test_cfg)
    assert test_cfg.use_rna   == False
    assert test_cfg.use_atac  == True
    assert test_cfg.use_poe   == False
    assert test_cfg.lambda_atac == 0.5
    enforce_modality_loss_contract(test_cfg)
    assert test_cfg.lambda_rna == 0.0
    assert test_cfg.lambda_anch == 0.1
    assert test_cfg.lambda_cons == 0.0

    for k in ["ABLATION_USE_RNA",
              "ABLATION_USE_ATAC",
              "ABLATION_USE_POE",
              "ABLATION_LAMBDA_ATAC",
              "ABLATION_MODALITY_DROPOUT"]:
        os.environ.pop(k, None)

    print("config: self-checks passed")
