"""Shared styles for the accepted six-method benchmark figures."""
from __future__ import annotations
import csv
import math
from pathlib import Path
from typing import Any, Iterable, Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

class CandidateFigureError(ValueError):
    pass


DENSITIES = (("0p5pct", "0.5% sensitivity"), ("1pct", "1% default"), ("2pct", "2% sensitivity"))

THRESHOLD_METRICS = (
    ("average_precision_selection_score", "AP", True),
    ("partial_aupr_recall_0_0p3_normalized", "pAUPR\nR≤0.3", True),
    ("max_f0_1", "max-F0.1", True),
)

FIXED_METRICS = (
    ("prediction_precision", "Precision", True),
    ("gt_recall", "Recall", True),
    ("f0_1", "F0.1", True),
    ("n_gt_hit_edges_or_edge_timepoints", "GT hits", True),
    ("mean_edge_mae", "MAE fidelity", False),
    ("mean_edge_medae", "MedAE fidelity", False),
    ("mean_edge_rmse", "RMSE fidelity", False),
)

SCOPE_LABELS = {"global": "Global", "zt_resolved": "ZT-resolved"}

METHOD_META = {
    "CircaGRN": ("RNA+ATAC", "Dynamic"),
    "CellOracle": ("RNA+ATAC", "Static"),
    "GENIE3": ("RNA", "Static"),
    "LINGER": ("RNA+ATAC", "Static"),
}

RANK_PALETTES = {
    "topology": {1: "#54278f", 2: "#756bb1", 3: "#bcbddc", 4: "#efedf5"},
    "fidelity": {1: "#ae017e", 2: "#f768a1", 3: "#fa9fb5", 4: "#fde0dd"},
    "threshold_free": {1: "#0c2c84", 2: "#2c7fb8", 3: "#7fcdbb", 4: "#edf8b1"},
}

GROUP_COLORS = {
    "Method": "#111111",
    "0.5%": "#7f8dbd",
    "1%": "#55b6c8",
    "2%": "#7f8dbd",
    "Fixed-density": "#55b6c8",
    "Threshold-free": "#e85d9c",
}

METHOD_META.update(Dictys=("RNA+ATAC", "Dynamic"), SCODE=("RNA", "Static"))

PERFORMANCE_METHODS = ("CircaGRN", "CellOracle", "Dictys", "GENIE3", "LINGER", "SCODE")

NA_COLOR = "#758084"

DEFAULT_DENSITY = "0p5pct"

DEFAULT_DENSITY_LABEL = "0.5%"

MATRIX_FONT_SIZE = 12.0

MATRIX_HEADER_HEIGHT = 1.25

MATRIX_DENSITY_TAG_FRACTION = 0.96

MATRIX_ROW_COLOR = "#fbfbfb"

MATRIX_CIRCAGRN_ROW_COLOR = "#d9d9d9"

MATRIX_MARKER_MIN_AREA = 150.0

MATRIX_MARKER_MAX_AREA = 430.0

DISPLAY_MARKER = "o"

METHOD_COLUMNS = ("Name", "Modality")

GROUP_LABELS = {
    "topology": "Edge recovery",
    "fidelity": "Weight fidelity",
    "threshold_free": "Ranking & PR",
}

DISPLAY_ORDER = PERFORMANCE_METHODS
N_RANKS = len(PERFORMANCE_METHODS)


def _rank_palette(source: dict[int, str]) -> dict[int, str]:
    start = np.asarray(to_rgb(source[min(source)]), dtype=float)
    stop = np.asarray(to_rgb(source[max(source)]), dtype=float)
    return {rank: to_hex(start + (stop - start) * ((rank - 1) / (N_RANKS - 1)))
            for rank in range(1, N_RANKS + 1)}

RANK_PALETTES = {family: _rank_palette(colors) for family, colors in RANK_PALETTES.items()}
GROUP_COLORS.update({"Edge recovery": RANK_PALETTES["topology"][2],
                     "Weight fidelity": RANK_PALETTES["fidelity"][2],
                     "Ranking & PR": RANK_PALETTES["threshold_free"][2]})


def _style():
    plt.rcParams.update({'font.family': 'sans-serif',
     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
     'font.size': 9.2,
     'axes.titlesize': 11.2,
     'axes.labelsize': 9.4,
     'xtick.labelsize': 8.8,
     'ytick.labelsize': 8.8,
     'legend.fontsize': 8.6,
     'axes.linewidth': 0.7,
     'axes.spines.top': False,
     'axes.spines.right': False,
     'xtick.major.width': 0.6,
     'ytick.major.width': 0.6,
     'xtick.major.size': 2.5,
     'ytick.major.size': 2.5,
     'legend.frameon': False,
     'figure.facecolor': 'white',
     'axes.facecolor': 'white',
     'savefig.facecolor': 'white',
     'svg.fonttype': 'none',
     'pdf.fonttype': 42,
     'ps.fonttype': 42,
     'axes.titleweight': 'bold'})

def _display_methods(scope):
    if scope not in SCOPE_LABELS:
        raise ValueError(f"Unknown scope: {scope}")
    return PERFORMANCE_METHODS

def _method_rows(rows, scope):
    selected = [r for r in rows if r["registered_scope"] == scope]
    if len(selected) != len(PERFORMANCE_METHODS) or {r["public_method"] for r in selected} != set(PERFORMANCE_METHODS):
        raise ValueError(f"Expected exactly six unique methods for {scope}")
    return {r["public_method"]: r for r in selected}

def _method_handles(scope, colors):
    return [Line2D([], [], color=colors[m], lw=1.2, marker="o", ms=3, label=m) for m in _display_methods(scope)]

def _global_note(fig, scope, y=0.005):
    pass

def _missing_row(stem, **fields):
    raise ValueError("This renderer requires accepted results for all six methods")


def _rank(values: dict[str, float], higher: bool) -> dict[str, int]:
    ordered = sorted(set(values.values()), reverse=higher)
    return {method: ordered.index(value) + 1 for method, value in values.items()}

def _benefit(values: dict[str, float], higher: bool) -> dict[str, float]:
    low, high = min(values.values()), max(values.values())
    if math.isclose(low, high):
        return {method: 0.5 for method in values}
    result = {method: (value - low) / (high - low) for method, value in values.items()}
    return result if higher else {method: 1.0 - score for method, score in result.items()}

def _aggregate_field(metric: str, density: str | None) -> str:
    if density is None:
        return f"macro_mean_{metric}"
    if metric == "n_gt_hit_edges_or_edge_timepoints":
        return f"{metric}_{density}_sum"
    return f"macro_mean_{metric}_{density}"

def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if path.exists() or not rows:
        raise CandidateFigureError(f"refusing source-data overwrite/empty write: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def _matrix_columns(setting: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if setting == "default_1pct":
        densities = (("1pct", "1%"),)
    elif setting == "all_sparsities":
        densities = tuple((key, label.split()[0]) for key, label in DENSITIES)
    else:
        raise CandidateFigureError(f"unknown matrix setting: {setting}")
    for density, density_label in densities:
        for index, (metric, label, higher) in enumerate(FIXED_METRICS):
            result.append(
                {
                    "metric": metric,
                    "label": label.replace(" fidelity", ""),
                    "display_label": label.replace(" fidelity", "") if setting == "default_1pct" else f"({density_label}) {label.replace(' fidelity', '')}",
                    "density": density,
                    "density_label": density_label,
                    "family": "topology" if index < 4 else "fidelity",
                    "higher": higher,
                    "field": _aggregate_field(metric, density),
                }
            )
    for metric, label, higher in THRESHOLD_METRICS:
        result.append(
            {
                "metric": metric,
                "label": label.replace("\nR≤0.3", ""),
                "display_label": label.replace("\n", " "),
                "density": "threshold_free",
                "density_label": "Threshold-free",
                "family": "threshold_free",
                "higher": higher,
                "field": _aggregate_field(metric, None),
            }
        )
    return result

def _capsule(
    axis: plt.Axes,
    x: float,
    width: float,
    y: float,
    label: str,
    color: str,
    *,
    height: float = 0.50,
    fontsize: float = 9.2,
) -> None:
    axis.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle=f"round,pad=0.02,rounding_size={height / 2:.3f}",
            facecolor=color,
            edgecolor="none",
            clip_on=False,
        )
    )
    axis.text(
        x + width / 2,
        y + height / 2,
        label,
        ha="center",
        va="center",
        color="white",
        fontsize=fontsize,
        fontweight="bold",
        clip_on=False,
    )

def _draw_method(axis: plt.Axes, y: float, method: str, colors: dict[str, str]) -> None:
    axis.text(
        -2.47,
        y,
        method,
        ha="left",
        va="center",
        fontsize=MATRIX_FONT_SIZE,
        fontweight="normal",
        color="#111111",
    )
    modality, _model = METHOD_META[method]
    _draw_modality_symbol(axis, -0.74, y, modality, scale=1.05)

def _draw_modality_symbol(
    axis: plt.Axes,
    x: float,
    y: float,
    modality: str,
    *,
    scale: float,
) -> None:
    symbols = ((x, "R"),) if modality == "RNA" else ((x - 0.17 * scale, "R"), (x + 0.17 * scale, "A"))
    for center, label in symbols:
        axis.scatter(
            center,
            y,
            s=118 * scale**2,
            marker="o",
            facecolor="white",
            edgecolor="#111111",
            linewidth=1.05,
            zorder=4,
            clip_on=False,
        )
        axis.text(
            center,
            y,
            label,
            ha="center",
            va="center",
            fontsize=6.8 * scale,
            fontweight="bold",
            color="#111111",
            zorder=5,
            clip_on=False,
        )

def _legend_modality_icon(
    axis: plt.Axes,
    x: float,
    y: float,
    *,
    atac: bool,
    spacing: float = 0.012,
) -> None:
    symbols = ((x, "R"),) if not atac else ((x - spacing, "R"), (x + spacing, "A"))
    for center, label in symbols:
        axis.scatter(center, y, s=76, marker="o", facecolor="white", edgecolor="#111111", linewidth=0.9, zorder=3)
        axis.text(center, y, label, ha="center", va="center", fontsize=6.2, fontweight="bold", color="#111111", zorder=4)

def _matrix_na_circle(axis: plt.Axes, x: float, y: float) -> None:
    """Draw the smallest score-circle size as a categorical NA marker."""
    axis.scatter(x, y, s=MATRIX_MARKER_MIN_AREA, marker=DISPLAY_MARKER, facecolor=NA_COLOR,
                 edgecolor="#5b666a", linewidth=0.85, zorder=3)
    axis.text(x, y, "NA", ha="center", va="center", color="white",
              fontsize=6.0, fontweight="bold", zorder=4)

def _bottom_legend_original(fig: plt.Figure, *, include_na: bool = False) -> None:
    axis = fig.add_axes([0.025, 0.004, 0.95, 0.145])
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")

    axis.text(0.01, 0.72, "Modality", ha="left", va="center", fontsize=MATRIX_FONT_SIZE, fontweight="bold")
    _legend_modality_icon(axis, 0.125, 0.72, atac=False)
    axis.text(0.153, 0.72, "RNA", ha="left", va="center", fontsize=12.0)
    _legend_modality_icon(axis, 0.270, 0.72, atac=True)
    axis.text(0.307, 0.72, "RNA+ATAC", ha="left", va="center", fontsize=12.0)

    axis.text(0.45, 0.72, "Relative score", ha="left", va="center", fontsize=MATRIX_FONT_SIZE, fontweight="bold")
    for index, (score, label) in enumerate(((0.0, "Low"), (0.5, ""), (1.0, "High"))):
        x = 0.645 + index * 0.075
        axis.scatter(x, 0.72, s=76 + 180 * score, marker=DISPLAY_MARKER, facecolor="white", edgecolor="#5b666a", linewidth=0.90)
        if label:
            axis.text(x, 0.39, label, ha="center", va="center", fontsize=11.5)
    if include_na:
        axis.scatter(0.895, 0.72, s=76, marker=DISPLAY_MARKER, facecolor=NA_COLOR,
                     edgecolor="#5b666a", linewidth=0.90)
        axis.text(0.895, 0.72, "NA", ha="center", va="center", color="white",
                  fontsize=4.5, fontweight="bold")
        axis.text(0.925, 0.72, "Unavailable", ha="left", va="center", fontsize=10.5, color=NA_COLOR)

    axis.text(0.01, 0.16, "Rank", ha="left", va="center", fontsize=MATRIX_FONT_SIZE, fontweight="bold")
    families = (("topology", "Edge recovery"), ("fidelity", "Weight fidelity"), ("threshold_free", "Ranking & PR"))
    starts = (0.080, 0.390, 0.695)
    box_starts = (0.220, 0.530, 0.850)
    for family_index, (family, label) in enumerate(families):
        start = starts[family_index]
        axis.text(start, 0.16, label, ha="left", va="center", fontsize=9.5)
        box_start = box_starts[family_index]
        for rank in range(1, N_RANKS + 1):
            axis.add_patch(Rectangle((box_start + (rank - 1) * 0.020, 0.075), 0.018, 0.17, facecolor=RANK_PALETTES[family][rank], edgecolor="#455358", linewidth=0.35))
        axis.text(box_start - 0.006, 0.16, "1", ha="right", va="center", fontsize=8.7)
        axis.text(box_start + N_RANKS * 0.020, 0.16, str(N_RANKS), ha="left", va="center", fontsize=8.7)

def _right_legend_original(fig: plt.Figure, *, include_na: bool = False) -> None:
    axis = fig.add_axes([0.815, 0.15, 0.18, 0.66])
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")

    axis.text(0.02, 0.97, "Modality", ha="left", va="top", fontsize=MATRIX_FONT_SIZE, fontweight="bold")
    _legend_modality_icon(axis, 0.16, 0.86, atac=False)
    axis.text(0.29, 0.86, "RNA", ha="left", va="center", fontsize=11.5)
    _legend_modality_icon(axis, 0.18, 0.76, atac=True, spacing=0.035)
    axis.text(0.36, 0.76, "RNA+ATAC", ha="left", va="center", fontsize=11.5)

    axis.text(0.02, 0.65, "Ranking", ha="left", va="top", fontsize=MATRIX_FONT_SIZE, fontweight="bold")
    legend_families = (("topology", "Edge"), ("fidelity", "Weight"), ("threshold_free", "PR"))
    for family_index, (family, label) in enumerate(legend_families):
        center = 0.24 + family_index * 0.26
        axis.text(center, 0.58, label, ha="center", va="center", fontsize=10.5)
        for rank in range(1, N_RANKS + 1):
            y = 0.51 - (rank - 1) * 0.044
            axis.add_patch(Rectangle((center - 0.055, y - 0.023), 0.11, 0.046, facecolor=RANK_PALETTES[family][rank], edgecolor="#455358", linewidth=0.35))
    axis.text(0.94, 0.51, "1", ha="center", va="center", fontsize=10.5)
    axis.text(0.94, 0.29, str(N_RANKS), ha="center", va="center", fontsize=10.5)
    axis.annotate("", xy=(0.94, 0.49), xytext=(0.94, 0.31), arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": "#111111"})

    axis.text(0.02, 0.21, "Relative score", ha="left", va="top", fontsize=MATRIX_FONT_SIZE, fontweight="bold")
    for index, (score, label) in enumerate(((0.0, "Low"), (0.5, ""), (1.0, "High"))):
        x = 0.18 + index * 0.27
        axis.scatter(x, 0.08, s=76 + 180 * score, marker=DISPLAY_MARKER, facecolor="white", edgecolor="#5b666a", linewidth=0.90)
        if label:
            axis.text(x, 0.005, label, ha="center", va="center", fontsize=10.5)
    if include_na:
        axis.scatter(0.13, -0.08, s=76, marker=DISPLAY_MARKER, facecolor=NA_COLOR,
                     edgecolor="#5b666a", linewidth=0.90, clip_on=False)
        axis.text(0.13, -0.08, "NA", ha="center", va="center", color="white",
                  fontsize=4.5, fontweight="bold", clip_on=False)
        axis.text(0.29, -0.08, "Unavailable", ha="left", va="center", fontsize=10.5,
                  color=NA_COLOR, clip_on=False)

def _metric_values(
    row_map: dict[str, dict[str, str]],
    column: dict[str, Any],
) -> tuple[dict[str, float], dict[str, int], dict[str, float]]:
    raw = {method: float(row_map[method][column["field"]]) for method in PERFORMANCE_METHODS if method in row_map}
    ranks = _rank(raw, bool(column["higher"]))
    benefits = _benefit(raw, bool(column["higher"]))
    return raw, ranks, benefits

def _split_default_matrix(
    aggregate: Sequence[dict[str, str]],
    scope: str,
    colors: dict[str, str],
    figures: Path,
    source_dir: Path,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    columns = [
        column
        for column in _matrix_columns("all_sparsities")
        if column["density"] in {DEFAULT_DENSITY, "threshold_free"}
    ]
    row_map = _method_rows(aggregate, scope)
    methods = _display_methods(scope)
    stem = f"benchmark2_fig4a_{scope}_default_0p5pct_performance_matrix"
    source: list[dict[str, Any]] = []
    fig, axis = plt.subplots(figsize=(10.25, 5.15))
    axis.set_xlim(-2.58, len(columns) - 0.42)
    axis.set_ylim(len(methods) + 0.88, -2.08)

    for y, method in enumerate(methods):
        row_color = MATRIX_CIRCAGRN_ROW_COLOR if method == "CircaGRN" else MATRIX_ROW_COLOR
        axis.add_patch(Rectangle((-2.55, y - 0.44), len(columns) + 2.05, 0.88, facecolor=row_color, linewidth=0, zorder=0))
        _draw_method(axis, y, method, colors)

    for x, column in enumerate(columns):
        axis.axvline(x - 0.50, color="white", linewidth=1.15, zorder=1)
        raw, ranks, benefits = _metric_values(row_map, column)
        for y, method in enumerate(methods):
            if method not in raw:
                _matrix_na_circle(axis, x, y)
                source.append(_missing_row(stem, setting="default_0p5pct", density=column["density"],
                                           metric_family=column["family"], metric=column["metric"],
                                           display_shape="smallest_gray_circle_with_NA",
                                           display_sentinel="minimum_circle_size_categorical_only"))
                continue
            axis.scatter(
                x,
                y,
                s=MATRIX_MARKER_MIN_AREA + (MATRIX_MARKER_MAX_AREA - MATRIX_MARKER_MIN_AREA) * benefits[method],
                marker=DISPLAY_MARKER,
                facecolor=RANK_PALETTES[column["family"]][ranks[method]],
                edgecolor="#5b666a",
                linewidth=0.85,
                zorder=3,
            )
            source.append(
                {
                    "figure": stem,
                    "setting": "default_0p5pct",
                    "density": column["density"],
                    "metric_family": column["family"],
                    "metric": column["metric"],
                    "public_method": method,
                    "registered_scope": scope,
                    "raw_value": raw[method],
                    "higher_is_better": column["higher"],
                    "endpoint_rank": ranks[method],
                    "display_normalized_performance": benefits[method],
                    "display_shape": "circle",
                }
            )
    axis.axvline(len(columns) - 0.50, color="white", linewidth=1.15, zorder=1)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)

    header_y = -1.88
    _capsule(axis, -2.54, 2.05, header_y, "Method", GROUP_COLORS["Method"], height=MATRIX_HEADER_HEIGHT, fontsize=MATRIX_FONT_SIZE)
    _capsule(axis, -0.46, 3.96, header_y, "Edge recovery", GROUP_COLORS["Edge recovery"], height=MATRIX_HEADER_HEIGHT, fontsize=MATRIX_FONT_SIZE)
    _capsule(axis, 3.54, 2.96, header_y, "Weight fidelity", GROUP_COLORS["Weight fidelity"], height=MATRIX_HEADER_HEIGHT, fontsize=MATRIX_FONT_SIZE)
    _capsule(axis, 6.54, 2.96, header_y, "Ranking & PR", GROUP_COLORS["Ranking & PR"], height=MATRIX_HEADER_HEIGHT, fontsize=MATRIX_FONT_SIZE)
    label_y = len(methods) + 0.18
    axis.text(-1.98, label_y, "Name", ha="center", va="center", rotation=90, rotation_mode="anchor", fontsize=MATRIX_FONT_SIZE)
    axis.text(-0.74, label_y, "Modality", ha="center", va="center", rotation=90, rotation_mode="anchor", fontsize=MATRIX_FONT_SIZE)
    for x, column in enumerate(columns):
        axis.text(x, label_y, column["label"], ha="center", va="center", rotation=90, rotation_mode="anchor", fontsize=MATRIX_FONT_SIZE)
    _right_legend(fig, include_na=scope == "global")
    _global_note(fig, scope, 0.025)
    axis.set_title(f"{SCOPE_LABELS[scope]} performance at {DEFAULT_DENSITY_LABEL} sparsity", pad=22, fontsize=MATRIX_FONT_SIZE)
    fig.subplots_adjust(left=0.02, right=0.805, top=0.84, bottom=0.21)
    _write_csv(source_dir / f"{stem}.csv", source)
    return stem, _save(fig, figures, stem), source

def _vertical_groups() -> tuple[tuple[str, str, list[dict[str, Any]]], ...]:
    all_columns = _matrix_columns("all_sparsities")
    groups: list[tuple[str, str, list[dict[str, Any]]]] = []
    for density_key, density_label in DENSITIES:
        columns = [item for item in all_columns if item["density"] == density_key]
        groups.append((density_key, density_label.split()[0], columns))
    ranking = [item for item in all_columns if item["density"] == "threshold_free"]
    groups.append(("threshold_free", "Ranking & PR", ranking))
    return tuple(groups)

def _vertical_all_sparsities_matrix(
    aggregate: Sequence[dict[str, str]],
    scope: str,
    colors: dict[str, str],
    figures: Path,
    source_dir: Path,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    groups = _vertical_groups()
    row_map = _method_rows(aggregate, scope)
    methods = _display_methods(scope)
    stem = f"benchmark2_fig4a_{scope}_all_sparsities_vertical_performance_matrix"
    source: list[dict[str, Any]] = []
    row_height = 1.15
    block_gap = 0.35
    ranking_header_height = 1.80
    cursor = 0.0
    layout: list[tuple[str, str, list[dict[str, Any]], float, float]] = []
    for density, group_label, columns in groups:
        local_header = ranking_header_height if density == "threshold_free" else 0.0
        band_y = cursor + local_header
        layout.append((density, group_label, columns, cursor, band_y))
        cursor = band_y + len(methods) * row_height + block_gap
    total_height = cursor - block_gap
    fig, axis = plt.subplots(figsize=(8.45, 9.10 + (len(methods) - 4) * 1.25))
    axis.set_xlim(-2.58, 7.28)
    axis.set_ylim(total_height + 0.18, -2.12)

    for block_index, (density, group_label, columns, start, band_y) in enumerate(layout):
        if density == "threshold_free":
            x_positions = np.linspace(0.68, 5.32, len(columns))
            cell_edges = np.linspace(-0.50, 6.50, len(columns) + 1)
            _capsule(
                axis,
                -0.46,
                6.96,
                start + 0.03,
                "Ranking & PR",
                GROUP_COLORS["Ranking & PR"],
                height=1.05,
                fontsize=MATRIX_FONT_SIZE,
            )
            for x, column in zip(x_positions, columns):
                axis.text(x, start + 1.43, column["label"], ha="center", va="center", fontsize=MATRIX_FONT_SIZE, color="#28373b")
        else:
            x_positions = np.arange(len(columns), dtype=float)
            cell_edges = np.arange(-0.50, len(columns) + 0.50, 1.0)
        for method_index, method in enumerate(methods):
            y = band_y + (method_index + 0.5) * row_height
            row_color = MATRIX_CIRCAGRN_ROW_COLOR if method == "CircaGRN" else MATRIX_ROW_COLOR
            axis.add_patch(Rectangle((-2.55, y - row_height / 2 + 0.02), 9.05, row_height - 0.04, facecolor=row_color, linewidth=0, zorder=-1))
            _draw_method(axis, y, method, colors)
        for edge in cell_edges:
            axis.vlines(edge, band_y, band_y + len(methods) * row_height, color="white", linewidth=1.1, zorder=1)
        for x, column in zip(x_positions, columns):
            raw, ranks, benefits = _metric_values(row_map, column)
            for method_index, method in enumerate(methods):
                y = band_y + (method_index + 0.5) * row_height
                if method not in raw:
                    _matrix_na_circle(axis, x, y)
                    source.append(_missing_row(stem, setting="all_sparsities_vertical", density=density,
                                               metric_family=column["family"], metric=column["metric"],
                                               display_shape="smallest_gray_circle_with_NA",
                                               display_sentinel="minimum_circle_size_categorical_only"))
                    continue
                axis.scatter(
                    x,
                    y,
                    s=MATRIX_MARKER_MIN_AREA + (MATRIX_MARKER_MAX_AREA - MATRIX_MARKER_MIN_AREA) * benefits[method],
                    marker=DISPLAY_MARKER,
                    facecolor=RANK_PALETTES[column["family"]][ranks[method]],
                    edgecolor="#5b666a",
                    linewidth=0.85,
                    zorder=3,
                )
                source.append(
                    {
                        "figure": stem,
                        "setting": "all_sparsities_vertical",
                        "density": density,
                        "display_group": group_label,
                        "metric_family": column["family"],
                        "metric": column["metric"],
                        "public_method": method,
                        "registered_scope": scope,
                        "raw_value": raw[method],
                        "higher_is_better": column["higher"],
                        "endpoint_rank": ranks[method],
                        "display_normalized_performance": benefits[method],
                        "display_shape": "circle",
                    }
                )
        band_height = len(methods) * row_height
        tag_height = band_height * MATRIX_DENSITY_TAG_FRACTION
        tag_y = band_y + (band_height - tag_height) / 2
        tag_label = "Full ranking" if density == "threshold_free" else group_label
        axis.add_patch(FancyBboxPatch((6.72, tag_y), 0.38, tag_height, boxstyle="round,pad=0.02,rounding_size=0.16", facecolor="#000000", edgecolor="none", clip_on=False))
        axis.text(6.91, tag_y + tag_height / 2, tag_label, rotation=90, ha="center", va="center", fontsize=MATRIX_FONT_SIZE, color="white", fontweight="normal")
        if block_index < len(layout) - 1:
            axis.hlines(band_y + band_height + block_gap / 2, -2.54, 7.15, color="#ffffff", linewidth=2.0)

    capsule_y = -1.98
    _capsule(axis, -2.54, 2.05, capsule_y, "Method", GROUP_COLORS["Method"], height=MATRIX_HEADER_HEIGHT, fontsize=MATRIX_FONT_SIZE)
    _capsule(axis, -0.46, 3.96, capsule_y, "Edge recovery", GROUP_COLORS["Edge recovery"], height=MATRIX_HEADER_HEIGHT, fontsize=MATRIX_FONT_SIZE)
    _capsule(axis, 3.54, 2.96, capsule_y, "Weight fidelity", GROUP_COLORS["Weight fidelity"], height=MATRIX_HEADER_HEIGHT, fontsize=MATRIX_FONT_SIZE)
    header_y = -0.37
    axis.text(-2.47, header_y, "Name", ha="left", va="center", fontsize=MATRIX_FONT_SIZE)
    axis.text(-1.05, header_y, "Modality", ha="center", va="center", fontsize=MATRIX_FONT_SIZE)
    for x, column in enumerate(groups[0][2]):
        axis.text(x, header_y, column["label"], ha="center", va="center", fontsize=MATRIX_FONT_SIZE, color="#28373b")
    _bottom_legend(fig, include_na=scope == "global")
    _global_note(fig, scope, 0.003)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(f"{SCOPE_LABELS[scope]} performance across sparsities", pad=22, fontsize=MATRIX_FONT_SIZE)
    fig.subplots_adjust(left=0.02, right=0.985, top=0.94, bottom=0.155)
    _write_csv(source_dir / f"{stem}.csv", source)
    return stem, _save(fig, figures, stem), source

def _sparsity_profiles(aggregate, scope, colors, figures, source_dir):
    by_method = _method_rows(aggregate, scope)
    metrics = (("prediction_precision", "Precision"), ("gt_recall", "Recall"),
               ("f0_1", "F0.1"), ("mean_edge_mae", "MAE"))
    stem = f"benchmark2_{scope}_absolute_sparsity_profiles"
    source = []
    fig, axes = plt.subplots(1, 4, figsize=(7.8, 3.15))
    density_keys = [key for key, _ in DENSITIES]
    for i, (axis, (metric, label)) in enumerate(zip(axes, metrics)):
        for method in _display_methods(scope):
            if method not in by_method:
                source.extend(_missing_row(stem, metric=metric, density=d) for d in density_keys)
                continue
            values = [float(by_method[method][_aggregate_field(metric, d)]) for d in density_keys]
            axis.plot(range(3), values, color=colors[method], marker="o", linewidth=1.3, markersize=4)
            source.extend({"figure": stem, "registered_scope": scope, "metric": metric,
                           "public_method": method, "density": d, "raw_value": v,
                           "higher_is_better": metric != "mean_edge_mae"} for d, v in zip(density_keys, values))
        axis.set_xticks(range(3), [label.split()[0] for _, label in DENSITIES])
        axis.set_title(label)
        axis.grid(axis="y", color="#e1e6e8", linewidth=0.6)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=False)
        if i == 0:
            axis.set_ylabel("Metric value")
    fig.legend(handles=_method_handles(scope, colors), ncol=len(_display_methods(scope)), loc="lower center", bbox_to_anchor=(0.5, 0.045))
    _global_note(fig, scope, -0.015)
    fig.suptitle(f"{SCOPE_LABELS[scope]} sparsity sensitivity", y=0.99, fontsize=10)
    fig.tight_layout(rect=(0.01, 0.19, 0.995, 0.91), w_pad=1.2)
    _write_csv(source_dir / f"{stem}.csv", source)
    return stem, _save(fig, figures, stem), source

def _radar(aggregate, scope, colors, figures, source_dir):
    by_method = _method_rows(aggregate, scope)
    stem = f"benchmark2_{scope}_performance_profiles_radar"
    source = []
    labels = ("Precision", "Recall", "F0.1", "GT hits", "MAE", "MedAE", "RMSE")
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 3.8), subplot_kw={"projection": "polar"})
    for axis, (density, density_label) in zip(axes, DENSITIES):
        profiles = {method: [] for method in PERFORMANCE_METHODS if method in by_method}
        for metric, _, higher in FIXED_METRICS:
            raw = {method: float(by_method[method][_aggregate_field(metric, density)]) for method in PERFORMANCE_METHODS if method in by_method}
            benefit = _benefit(raw, higher)
            for method in _display_methods(scope):
                if method not in raw:
                    source.append(_missing_row(stem, density=density, metric=metric))
                    continue
                profiles[method].append(benefit[method])
                source.append({"figure": stem, "registered_scope": scope, "density": density, "metric": metric,
                               "public_method": method, "raw_value": raw[method], "raw_higher_is_better": higher,
                               "display_normalized_performance": benefit[method]})
        for method in profiles:
            axis.plot(np.r_[angles, angles[0]], np.r_[profiles[method], profiles[method][0]],
                      color=colors[method], linewidth=1.15, marker="o", markersize=3)
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(angles, labels)
        axis.tick_params(axis="x", pad=8)
        axis.set_ylim(0, 1)
        axis.set_yticks([0.5, 1.0], ["0.5", "1.0"])
        axis.set_rlabel_position(68)
        axis.grid(color="#d9e0e2", linewidth=0.55)
        axis.spines["polar"].set_color("#aeb9bc")
        axis.set_title(density_label.split()[0], pad=15)
    fig.legend(handles=_method_handles(scope, colors), ncol=len(_display_methods(scope)), loc="lower center", bbox_to_anchor=(0.5, 0.03))
    _global_note(fig, scope, -0.02)
    fig.suptitle(f"{SCOPE_LABELS[scope]} performance profiles", y=0.99, fontsize=10)
    fig.subplots_adjust(left=0.045, right=0.955, top=0.78, bottom=0.22, wspace=0.68)
    _write_csv(source_dir / f"{stem}.csv", source)
    return stem, _save(fig, figures, stem), source

def _bottom_legend(fig, **kwargs):
    return _bottom_legend_original(fig, include_na=False)

def _right_legend(fig, **kwargs):
    return _right_legend_original(fig, include_na=False)

def _save(fig, directory, stem):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return [f"{stem}.{extension}" for extension in ("png", "pdf", "svg")]
