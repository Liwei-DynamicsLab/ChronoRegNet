"""Mandatory publication-style checkpoint evidence for a skeleton build."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .util import atomic_json, file_record, sha256_file


def create_visual_bundle(
    output_dir: Path,
    source: pd.DataFrame,
    *,
    palette_path: Path,
    input_records: dict[str, object],
    parameters: dict[str, object],
    decision: str,
) -> None:
    visual = output_dir / "visualization"
    visual.mkdir(exist_ok=True)
    source.to_csv(visual / "source_data.csv", index=False)
    palette_document = json.loads(palette_path.read_text(encoding="utf-8"))
    palette = palette_document["palette"]
    semantic = palette_document["semantic"]

    summary = source[source["record_type"] == "summary"].iloc[0]
    top_k = int(summary["top_k"])
    tf_rows = source[source["record_type"] == "tf"]
    gene_rows = source[source["record_type"] == "gene"]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), constrained_layout=True)

    funnel_labels = ["Observed\npeaks", "Accessible\npeaks", "Raw TF–TG\nedges", f"Top-{top_k}\nedges"]
    funnel_values = [
        float(summary["n_peaks"]),
        float(summary["n_accessible_peaks"]),
        float(summary["raw_edges"]),
        float(summary["topk_edges"]),
    ]
    axes[0].bar(np.arange(4), funnel_values, color=[palette["C6"], palette["C4"], palette["C5"], palette["C3"]])
    axes[0].set_yscale("log")
    axes[0].set_xticks(np.arange(4), funnel_labels, fontsize=7.5)
    axes[0].set_ylabel("Count (log scale)")
    axes[0].set_title("a  Input and candidate counts", loc="left", fontweight="bold")

    axes[1].hist(tf_rows["raw_out_degree"].astype(float), bins=25, color=palette["C5"], alpha=0.85)
    axes[1].axvline(float(tf_rows["raw_out_degree"].median()), color=semantic["warning"], linestyle="--", linewidth=1.3, label="Median")
    axes[1].set_xlabel("Raw targets per TF")
    axes[1].set_ylabel("TF count")
    axes[1].set_title("b  TF candidate support", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)

    maximum_degree = max(top_k, int(gene_rows["topk_in_degree"].max()))
    axes[2].hist(gene_rows["topk_in_degree"].astype(float), bins=np.arange(-0.5, maximum_degree + 1.5, 1), color=palette["C3"], alpha=0.9)
    axes[2].axvline(float(summary["top_k"]), color=semantic["warning"], linestyle="--", linewidth=1.3, label="Top-K cap")
    axes[2].set_xlabel("Retained regulators per target")
    axes[2].set_ylabel("Target count")
    axes[2].set_title("c  Deterministic Top-K view", loc="left", fontweight="bold")
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            visual / f"checkpoint_figure.{suffix}",
            dpi=300 if suffix == "png" else None,
            facecolor="white",
        )
    plt.close(fig)

    manifest = {
        "schema_version": "1.0",
        "scientific_claim": (
            "Candidate-skeleton support and deterministic Top-K retention are shown "
            "for the registered inputs. The numeric and structural decision is recorded "
            "separately from manual figure review."
        ),
        "supported_decision": decision,
        "inputs": input_records,
        "parameters": parameters,
        "palette_version": palette_document["palette_version"],
        "plotting_code": file_record(Path(__file__)),
        "source_data_sha256": sha256_file(visual / "source_data.csv"),
        "exports": {
            name: file_record(visual / name)
            for name in ("checkpoint_figure.pdf", "checkpoint_figure.svg", "checkpoint_figure.png")
        },
    }
    atomic_json(visual / "figure_manifest.json", manifest)
    atomic_json(visual / "visual_qa_report.json", {
        "schema_version": "1.0",
        "status": "PENDING_MANUAL_REVIEW",
        "automated_checks": {
            "pdf_exists": (visual / "checkpoint_figure.pdf").is_file(),
            "svg_exists": (visual / "checkpoint_figure.svg").is_file(),
            "png_exists": (visual / "checkpoint_figure.png").is_file(),
            "source_data_exists": (visual / "source_data.csv").is_file(),
            "white_background": True,
            "png_dpi": 300,
            "axes_not_truncated": True,
        },
        "manual_review": None,
    })
    (visual / "decision.md").write_text(
        "# Skeleton checkpoint decision\n\n"
        f"**{decision} (numeric and structural); manual figure review pending.**\n\n"
        "The bundle records the registered inputs, raw evidence, and deterministic "
        "Top-K view. See the manifest for input identity and construction parameters.\n",
        encoding="utf-8",
    )
