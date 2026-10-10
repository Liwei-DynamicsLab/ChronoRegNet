"""Render the frozen Stage1 encoder UMAP figure from published source data."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source_data.csv"
PALETTE = HERE.parents[2] / "packages/execution_support/src/chronoregnet_runtime/palette.json"
SOURCE_SHA256 = "d6254c6ffa0f990cee03a9b0629377d1bbf6a042a6a1b95de0655e044b966071"
PALETTE_SHA256 = "8e01e73aba58b54db232d4e145a0b6474166a52814b28d37be24f5a3bd6437f5"
PALETTE_VERSION = "stage1-config-2026-08-18-stage1-finalization-v1"
INTERPRETATION_LIMIT = (
    "The formal ClockVAE latent is one circular phase angle. These UMAPs use "
    "high-dimensional input or metadata-conditioned encoder backbone states; "
    "they are descriptive embeddings, not replacement latent variables."
)
PANELS = (
    ("input_rna", "Raw RNA", "true_h", "phase"),
    ("encoder_rna", "RNA encoder", "true_h", "phase"),
    ("input_atac", "Raw ATAC", "true_h", "phase"),
    ("encoder_atac", "ATAC encoder", "true_h", "phase"),
    ("encoder_joint", "True phase", "true_h", "phase"),
    ("encoder_joint", "Predicted phase", "pred_h", "phase"),
    ("encoder_joint", "Circular error", "error_h", "error"),
    ("encoder_joint", "Posterior κ", "kappa", "kappa"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    return {"name": path.name, "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def square_limits(frame: pd.DataFrame, prefix: str) -> tuple[tuple[float, float], tuple[float, float]]:
    x = frame[f"{prefix}_umap1"].to_numpy(float)
    y = frame[f"{prefix}_umap2"].to_numpy(float)
    span = max(float(np.ptp(x)), float(np.ptp(y))) * 1.07
    xc, yc = (float(x.min()) + float(x.max())) / 2, (float(y.min()) + float(y.max())) / 2
    return (xc - span / 2, xc + span / 2), (yc - span / 2, yc + span / 2)


def render(frame: pd.DataFrame, palette: dict, out: Path) -> dict:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    zt = palette["zeitgeber_time"]
    phase_colors = [zt[f"ZT{hour}"] for hour in (0, 4, 8, 12, 16, 20)]
    phase_map = LinearSegmentedColormap.from_list(
        "stage1_cyclic_phase", phase_colors + [phase_colors[0]], N=512
    )
    c = palette["palette"]
    error_map = LinearSegmentedColormap.from_list(
        "stage1_error", ["#F1EFEC", c["C2"], c["C1"]], N=256
    )
    kappa_map = LinearSegmentedColormap.from_list(
        "stage1_kappa", ["#E6EAF0", c["C5"]], N=256
    )
    kappa_max = float(frame["kappa"].quantile(0.99))
    norms = {
        "phase": Normalize(0, 24),
        "error": Normalize(0, 3),
        "kappa": Normalize(0, kappa_max),
    }
    maps = {"phase": phase_map, "error": error_map, "kappa": kappa_map}

    figure = plt.figure(figsize=(18.8, 4.1))
    left, gap, panel_width, bottom, panel_height = .022, .015, 2 / 18.8, .300, 2 / 4.1
    panel_positions = [left + i * (panel_width + gap) for i in range(8)]
    assert panel_positions[-1] + panel_width < .99
    limits = {prefix: square_limits(frame, prefix) for prefix in {p[0] for p in PANELS}}
    axes = []
    for i, (prefix, title, field, scale) in enumerate(PANELS):
        x0 = panel_positions[i]
        axis = figure.add_axes([x0, bottom, panel_width, panel_height])
        axis.scatter(
            frame[f"{prefix}_umap1"], frame[f"{prefix}_umap2"],
            c=frame[field], cmap=maps[scale], norm=norms[scale],
            s=1.0, alpha=.58, linewidths=0, rasterized=True,
        )
        axis.set_xlim(*limits[prefix][0])
        axis.set_ylim(*limits[prefix][1])
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        figure.text(x0 + panel_width / 2, .827, title, ha="center",
                    va="bottom", fontsize=9.6)
        axes.append(axis)

    group_names = ("RNA branch", "ATAC branch", "Joint encoder", "Diagnostics")
    for j, name in enumerate(group_names):
        x1 = panel_positions[2 * j]
        x2 = panel_positions[2 * j + 1] + panel_width
        figure.text((x1 + x2) / 2, .946, name, ha="center", va="center",
                    fontsize=11, fontweight="bold")
        figure.add_artist(plt.Line2D([x1, x2], [.908, .908],
                                     transform=figure.transFigure,
                                     color="#B8C0C4", lw=.8))

    bars = (
        (0, 6, "phase", "Circadian phase (h)", [0, 4, 8, 12, 16, 20, 24], "neither"),
        (6, 1, "error", "Absolute error (h)", [0, 1.5, 3], "max"),
        (7, 1, "kappa", "Posterior κ", [0, round(kappa_max / 2, 1), round(kappa_max, 1)], "max"),
    )
    for start, count, scale, label, ticks, extension in bars:
        x0 = panel_positions[start] + (.018 if count == 1 else .005)
        width = panel_positions[start + count - 1] + panel_width - x0 - (.018 if count == 1 else .005)
        cax = figure.add_axes([x0, .150, width, .028])
        mappable = ScalarMappable(norm=norms[scale], cmap=maps[scale])
        colorbar = figure.colorbar(mappable, cax=cax, orientation="horizontal",
                                   extend=extension)
        colorbar.set_ticks(ticks)
        colorbar.ax.tick_params(labelsize=8, length=2, pad=2)
        colorbar.set_label(label, fontsize=8.5, labelpad=3)
        colorbar.outline.set_linewidth(.55)

    figure.text(.022, .030,
                "Synthetic paired RNA–ATAC cells (n = 20,000) · Independent UMAPs for each input/encoder state; joint panels share coordinates",
                fontsize=8, color="#4F585C", va="bottom")
    out.mkdir(parents=True, exist_ok=False)
    paths = {ext: out / f"checkpoint_figure.{ext}" for ext in ("png", "svg", "pdf")}
    figure.savefig(paths["png"], dpi=300, facecolor="white")
    figure.savefig(paths["svg"], facecolor="white")
    figure.savefig(paths["pdf"], facecolor="white")
    geometry = [
        {"panel": i + 1, "width_in": round(ax.get_position().width * 18.8, 4),
         "height_in": round(ax.get_position().height * 4.1, 4)}
        for i, ax in enumerate(axes)
    ]
    plt.close(figure)
    return {
        "files": {ext: file_record(path) for ext, path in paths.items()},
        "axis_geometry": geometry,
        "error_color_cap_h": 3.0,
        "error_above_cap_n": int((frame["error_h"] > 3.0).sum()),
        "kappa_color_cap_q99": kappa_max,
        "kappa_above_cap_n": int((frame["kappa"] > kappa_max).sum()),
        "per_panel_n": len(frame),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--palette", type=Path, default=PALETTE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    palette_path = args.palette.resolve()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output: {out}")
    if sha256(source) != SOURCE_SHA256:
        raise ValueError("Input does not match the frozen Stage1 figure source")
    if sha256(palette_path) != PALETTE_SHA256:
        raise ValueError("Palette does not match the frozen Stage1 figure palette")
    frame = pd.read_csv(source)
    palette = json.loads(palette_path.read_text(encoding="utf-8"))
    if palette.get("palette_version") != PALETTE_VERSION:
        raise ValueError("Palette version differs from the frozen figure")
    expected = {"cell_id", "true_h", "pred_h", "error_h", "kappa"}
    expected |= {f"{prefix}_umap{dim}" for prefix in {p[0] for p in PANELS} for dim in (1, 2)}
    if not expected.issubset(frame.columns):
        raise ValueError("Frozen Stage1 source is missing required columns")
    if len(frame) != 20000 or frame.cell_id.nunique() != len(frame) or frame[list(expected)].isna().any().any():
        raise ValueError("Frozen Stage1 source has missing or duplicate cells")
    visual_dir = out / "visualization"
    result = render(frame, palette, visual_dir)
    shutil.copy2(source, visual_dir / "source_data.csv")
    (visual_dir / "figure_manifest.json").write_text(json.dumps({
        "schema_version": "1.0", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": sys.platform, "stage": "Stage1", "status": "RENDERED",
        "selection": "Retain in local GitHub candidate; manuscript placement unconfirmed",
        "render_only": True,
        "scientific_claim": "Parallel RNA and ATAC encoders carry phase structure into a joint representation whose predicted phase is visualized alongside circular error and posterior concentration.",
        "interpretation_limit": INTERPRETATION_LIMIT,
        "archetype": "quantitative grid; one-row story strip",
        "panel_order": [
            {"panel": i + 1, "prefix": prefix, "title": title,
             "color_field": field, "scale": scale}
            for i, (prefix, title, field, scale) in enumerate(PANELS)
        ],
        "n_cells": len(frame), "downsampling": False,
        "input": file_record(source),
        "palette": {**file_record(palette_path), "version": palette["palette_version"]},
        "plotting_code": file_record(Path(__file__).resolve()),
        "rendering": result,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with Image.open(visual_dir / "checkpoint_figure.png") as image:
        size = image.size
        dpi = image.info.get("dpi", (0, 0))
        white = all(min(image.convert("RGB").getpixel(p)) >= 245 for p in
                    ((0, 0), (size[0] - 1, 0), (0, size[1] - 1), (size[0] - 1, size[1] - 1)))
    geometry_ok = all(abs(g["width_in"] - g["height_in"]) < .02 for g in result["axis_geometry"])
    qa = {
        "status": "PASS" if geometry_ok and white and dpi[0] >= 299 else "FAIL",
        "all_20000_cells_each_panel": result["per_panel_n"] == 20000,
        "all_panel_axes_square_without_data_distortion": geometry_ok,
        "png_size": size, "png_dpi": dpi, "white_corners": white,
        "svg_editable_text": "<text" in (visual_dir / "checkpoint_figure.svg").read_text(encoding="utf-8"),
        "pdf_valid": (visual_dir / "checkpoint_figure.pdf").read_bytes()[:5] == b"%PDF-",
        "selection": "Retain in local GitHub candidate; manuscript placement unconfirmed",
    }
    (visual_dir / "visual_qa_report.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    passed = qa["status"] == "PASS" and qa["svg_editable_text"] and qa["pdf_valid"]
    decision = "PASS" if passed else "FAIL"
    (visual_dir / "decision.md").write_text(
        "# Decision\n\n"
        f"Technical {decision}: one-row, eight-panel Stage1 rerender from frozen source; "
        "no training or embedding recomputation. Selected for local GitHub retention; "
        "manuscript placement remains unconfirmed.\n",
        encoding="utf-8",
    )
    if not passed:
        raise RuntimeError("Stage1 figure QA failed")
    print(f"STAGE1_STORY_STRIP_PASS {out} panels=8 cells={len(frame)} png={size}")


if __name__ == "__main__":
    main()
