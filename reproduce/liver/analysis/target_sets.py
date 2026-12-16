"""Selected three-sparsity target and endpoint ORA; no expression-based background."""
from __future__ import annotations
from pathlib import Path
import hashlib
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
CELL_TYPES = ["Hep.PV", "Hep.CV", "Endothelial", "Kupffer cells", "Fibroblasts"]
CT_SLUGS = {"Hep.PV":"Hep_PV", "Hep.CV":"Hep_CV", "Endothelial":"Endothelial", "Kupffer cells":"Kupffer_cells", "Fibroblasts":"Fibroblasts"}
MODES = ["Light dominant", "Dark dominant"]
SPARSITIES = {0.005:"retention_fraction_0p5pct", 0.01:"retention_fraction_1pct", 0.02:"retention_fraction_2pct"}
DATABASE_ORDER = ["GO_BP", "KEGG", "Reactome", "WikiPathways"]
MIN_TERM = 10
MAX_TERM = 500
MIN_OVERLAP = 3
PRIMARY_SPARSITY = 0.01
MAX_DISPLAY_TERMS = 20

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
def load_backgrounds(skeleton_root: Path) -> tuple[dict[str, dict[str, set[str]]], pd.DataFrame]:
    backgrounds: dict[str, dict[str, set[str]]] = {}
    rows: list[dict[str, Any]] = []
    for cell_type in CELL_TYPES:
        path = skeleton_root / CT_SLUGS[cell_type] / "skeleton_integrated.npz"
        with np.load(path, allow_pickle=False) as archive:
            target_index = archive["tfgb_top20_indices"].astype(int)
            genes = archive["gene_names"].astype(str)
            tfs = archive["tf_names"].astype(str)
        target_mask = np.bincount(target_index, minlength=len(genes)) > 0
        targets = set(genes[target_mask])
        endpoints = targets | set(tfs)
        backgrounds[cell_type] = {"target": targets, "endpoint": endpoints}
        for scope, values in backgrounds[cell_type].items():
            rows.append(
                {
                    "cell_type": cell_type,
                    "scope": scope,
                    "background_gene_count": len(values),
                    "skeleton_path": path.relative_to(skeleton_root).as_posix(),
                    "skeleton_sha256": sha256(path),
                }
            )
    return backgrounds, pd.DataFrame(rows)

def peak_modes(hours) -> np.ndarray:
    """Assign peaks on the unshifted ZT-anchored phase axis."""
    hours = np.asarray(hours, dtype=float)
    if not np.all(np.isfinite(hours) & (hours >= 0) & (hours < 24)):
        raise ValueError("Peak phase must be finite and in [0,24)")
    return np.where(hours < 12, MODES[0], MODES[1])


def prepare_edges(edge_path: Path) -> pd.DataFrame:
    edges = pd.read_csv(edge_path)
    required = {
        "cell_type",
        "tf",
        "target",
        "abs_peak_zt_h",
        *SPARSITIES.values(),
    }
    missing = sorted(required - set(edges.columns))
    if missing:
        raise RuntimeError(f"edge table lacks required columns: {missing}")
    # ORA uses the exported grid maximum. The TF display uses analytic extrema.
    edges["mode"] = peak_modes(edges["abs_peak_zt_h"])
    if set(edges["mode"]) != set(MODES):
        raise RuntimeError("both peak-time modes must be represented")
    return edges

def run_ora(
    edges: pd.DataFrame,
    backgrounds: dict[str, dict[str, set[str]]],
    databases: dict[str, dict[str, tuple[str, set[str]]]],
    old_module,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    database_unions = {
        database: set().union(*(genes for _, genes in terms.values()))
        for database, terms in databases.items()
    }
    results: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    membership_rows: list[dict[str, Any]] = []

    for cell_type in CELL_TYPES:
        for scope in ("endpoint", "target"):
            background = backgrounds[cell_type][scope]
            for database in DATABASE_ORDER:
                scoreable = background & database_unions[database]
                coverage_rows.append(
                    {
                        "cell_type": cell_type,
                        "scope": scope,
                        "database": database,
                        "background_gene_count": len(background),
                        "scoreable_gene_count": len(scoreable),
                        "background_coverage": len(scoreable) / len(background),
                    }
                )

    for sparsity, retention_column in SPARSITIES.items():
        retained = edges[edges[retention_column] > 0].copy()
        for cell_type in CELL_TYPES:
            for mode in MODES:
                edge_query = retained[
                    (retained["cell_type"] == cell_type) & (retained["mode"] == mode)
                ]
                target_genes = set(edge_query["target"].astype(str))
                endpoint_genes = target_genes | set(edge_query["tf"].astype(str))
                for scope, query_raw in (("endpoint", endpoint_genes), ("target", target_genes)):
                    background = backgrounds[cell_type][scope]
                    query_all = query_raw & background
                    for gene in sorted(query_all):
                        membership_rows.append(
                            {
                                "cell_type": cell_type,
                                "scope": scope,
                                "sparsity": sparsity,
                                "mode": mode,
                                "gene": gene,
                                "is_tf_endpoint": bool(gene in set(edge_query["tf"].astype(str))),
                                "is_target_endpoint": bool(gene in target_genes),
                            }
                        )
                    for database in DATABASE_ORDER:
                        terms = databases[database]
                        scoreable = background & database_unions[database]
                        query = query_all & scoreable
                        N, n = len(scoreable), len(query)
                        start = len(results)
                        tested = 0
                        if n >= 5:
                            for term_id, (term_name, raw_genes) in terms.items():
                                genes = raw_genes & scoreable
                                K = len(genes)
                                if K < MIN_TERM or K > MAX_TERM:
                                    continue
                                tested += 1
                                overlap_genes = query & genes
                                k = len(overlap_genes)
                                p_value = float(hypergeom.sf(k - 1, N, K, n)) if k else 1.0
                                results.append(
                                    {
                                        "cell_type": cell_type,
                                        "scope": scope,
                                        "sparsity": sparsity,
                                        "mode": mode,
                                        "database": database,
                                        "term_id": term_id,
                                        "term_name": term_name,
                                        "background_scoreable": N,
                                        "query_total_genes": len(query_all),
                                        "query_scoreable_genes": n,
                                        "term_size": K,
                                        "overlap": k,
                                        "gene_ratio": k / n,
                                        "background_ratio": K / N,
                                        "fold_enrichment": (k / n) / (K / N) if k else 0.0,
                                        "odds_ratio": old_module.odds_ratio(k, n, K, N),
                                        "p_value": p_value,
                                        "overlap_genes": ";".join(sorted(overlap_genes)),
                                    }
                                )
                        stop = len(results)
                        if stop > start:
                            adjusted = old_module.bh(
                                np.asarray([results[index]["p_value"] for index in range(start, stop)])
                            )
                            for index, q_value in zip(range(start, stop), adjusted):
                                results[index]["q_query"] = float(q_value)
                        query_rows.append(
                            {
                                "cell_type": cell_type,
                                "scope": scope,
                                "sparsity": sparsity,
                                "mode": mode,
                                "database": database,
                                "retained_edge_count": len(edge_query),
                                "query_total_genes": len(query_all),
                                "query_scoreable_genes": n,
                                "query_coverage": n / len(query_all) if query_all else np.nan,
                                "background_scoreable": N,
                                "tested_term_count": tested,
                                "status": "TESTED" if n >= 5 else "NOT_TESTED_LOW_QUERY_COVERAGE",
                            }
                        )

    table = pd.DataFrame(results)
    if table.empty:
        raise RuntimeError("ORA returned no tested pathways")
    table["q_global_audit"] = np.nan
    for _, index in table.groupby(["scope", "sparsity", "database"]).groups.items():
        index = np.asarray(list(index), dtype=int)
        table.loc[index, "q_global_audit"] = old_module.bh(
            table.loc[index, "p_value"].to_numpy()
        )
    key = ["cell_type", "scope", "mode", "database", "term_id"]
    sensitivity = table[
        table["sparsity"].isin([0.005, 0.020])
        & (table["q_query"] < 0.05)
        & (table["odds_ratio"] > 1.0)
        & (table["overlap"] >= MIN_OVERLAP)
    ]
    stable_keys = set(map(tuple, sensitivity[key].drop_duplicates().to_numpy()))
    table["replicated_at_0p5_or_2pct"] = [
        tuple(row) in stable_keys for row in table[key].to_numpy()
    ]
    return (
        table,
        pd.DataFrame(query_rows),
        pd.DataFrame(coverage_rows),
        pd.DataFrame(membership_rows),
    )

def gene_set(text: str) -> set[str]:
    return {value for value in str(text).split(";") if value}

def select_display_terms(table: pd.DataFrame, scope: str) -> pd.DataFrame:
    eligible = table[
        (table["scope"] == scope)
        & np.isclose(table["sparsity"], PRIMARY_SPARSITY)
        & (table["q_query"] < 0.05)
        & (table["odds_ratio"] > 1.0)
        & (table["overlap"] >= MIN_OVERLAP)
    ].copy()
    chosen: list[pd.Series] = []
    for cell_type in CELL_TYPES:
        for mode in MODES:
            candidates = eligible[
                (eligible["cell_type"] == cell_type) & (eligible["mode"] == mode)
            ].sort_values(
                ["q_query", "replicated_at_0p5_or_2pct", "odds_ratio", "overlap", "database", "term_id"],
                ascending=[True, False, False, False, True, True],
            )
            local: list[pd.Series] = []
            for _, row in candidates.iterrows():
                genes = gene_set(row["overlap_genes"])
                redundant = any(
                    len(genes & gene_set(previous["overlap_genes"]))
                    / max(1, len(genes | gene_set(previous["overlap_genes"])))
                    >= 0.60
                    for previous in local
                )
                if not redundant:
                    local.append(row)
                if len(local) == 2:
                    break
            if len(local) < 2:
                selected_keys = {(row["database"], row["term_id"]) for row in local}
                for _, row in candidates.iterrows():
                    if (row["database"], row["term_id"]) not in selected_keys:
                        local.append(row)
                    if len(local) == 2:
                        break
            chosen.extend(local)

    chosen_frame = pd.DataFrame(chosen)
    term_rank = (
        chosen_frame.groupby(["database", "term_id", "term_name"], as_index=False)
        .agg(
            best_q=("q_query", "min"),
            query_support=("cell_type", "size"),
            stable_support=("replicated_at_0p5_or_2pct", "sum"),
            best_odds_ratio=("odds_ratio", "max"),
        )
        .sort_values(
            ["query_support", "stable_support", "best_q", "best_odds_ratio", "database", "term_id"],
            ascending=[False, False, True, False, True, True],
        )
        .head(MAX_DISPLAY_TERMS)
    )
    keys = set(map(tuple, term_rank[["database", "term_id"]].to_numpy()))
    display = eligible[
        eligible[["database", "term_id"]].apply(tuple, axis=1).isin(keys)
    ].copy()
    order = list(map(tuple, term_rank[["database", "term_id"]].to_numpy()))
    display["term_order"] = pd.Categorical(
        display[["database", "term_id"]].apply(tuple, axis=1),
        categories=order,
        ordered=True,
    )
    return display.sort_values(["term_order", "cell_type", "mode"])
