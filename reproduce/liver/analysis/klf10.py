"""Keep the hepatocyte atlas comparison separate from whole-liver binding evidence."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom


def symbols(series):
    if series.isna().any() or series.astype(str).str.strip().eq("").any():
        raise ValueError("Missing gene symbol")
    return series.astype(str).str.strip().str.casefold()


def atlas_counts(genes):
    """Count distinct atlas targets before applying a phase-specific edge cutoff."""
    if symbols(genes.target).duplicated().any():
        raise ValueError("Need one row per atlas target")
    if not all(pd.api.types.is_bool_dtype(genes[col]) for col in ["present_PV", "present_CV"]):
        raise ValueError("Expected two complete Boolean membership columns")
    return len(genes), int((genes.present_PV | genes.present_CV).sum()), int(genes.present_PV.sum())


def match_network(targets, reference):
    """Match the retained targets against the three columns of Ruberto Figure 7 Source Data 1."""
    ref = reference[["node name", "Mfold", "pval"]].copy()
    ref.index = symbols(ref["node name"])
    if not ref.index.is_unique:
        raise ValueError("Repeated reference gene")
    for key in ["Mfold", "pval"]:
        ref[key] = pd.to_numeric(ref[key], errors="raise")
    present = ref.Mfold.notna() & ref.pval.notna()
    if not (np.isfinite(ref.loc[present, "Mfold"]).all() and ref.loc[present, "pval"].between(0, 1).all()):
        raise ValueError("Invalid ChIP annotation")
    query = set(symbols(targets))
    return len(ref), int(present.sum()), query.intersection(ref.index), query.intersection(ref.index[present])


def binding_statistics(matches, N, K):
    """Compute the upper tail conditional on membership of the published functional table."""
    if symbols(matches.target).duplicated().any():
        raise ValueError("Repeated query gene")
    listed = matches.public_node.notna()
    if not symbols(matches.loc[listed, "target"]).equals(symbols(matches.loc[listed, "public_node"])):
        raise ValueError("Functional table symbol differs from target")
    hits = matches.Mfold.notna() & matches.published_peak_pvalue.notna()
    if (hits & ~listed).any():
        raise ValueError("A gene outside the table cannot be an annotated match")
    n, x = int(listed.sum()), int(hits.sum())
    if not (0 < n <= N and 0 < K <= N and x <= K and n - x <= N - K):
        raise ValueError("Inconsistent functional table margins")
    return n, x, (x / n) / (K / N), float(hypergeom.sf(x - 1, N, K, n))


def check(source, network=None):
    atlas = pd.read_csv(source / "atlas_targets.csv")
    matches = pd.read_csv(source / "klf10_binding.csv")
    baseline = pd.read_csv(source / "klf10_reference.csv").iloc[0]
    totals = atlas_counts(atlas)
    n, x, ratio, p = binding_statistics(matches, baseline.N, baseline.K)
    if totals != (1154, 850, 832) or (len(matches), baseline.N, baseline.K, n, x) != (531, 795, 306, 11, 7):
        raise ValueError("Manuscript denominators changed")
    np.testing.assert_allclose([ratio, p], [baseline.ratio, baseline.exploratory_hypergeom_greater_p])
    if network is not None:
        N, K, present, annotated = match_network(matches.target, pd.read_csv(network))
        if (N, K) != (baseline.N, baseline.K) or present != set(symbols(matches.public_node.dropna())):
            raise ValueError("Functional table membership changed")
        if annotated != set(symbols(matches.loc[matches.functional_table_evidence == "annotated", "target"])):
            raise ValueError("Annotated target identities changed")
    print(f"Atlas targets {totals[0]}, fitted PV/CV union {totals[1]}, fitted PV {totals[2]}")
    print(f"Functional table: {x}/{n} matched vs {baseline.K}/{baseline.N}, ratio {ratio:.4f}, P = {p:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", type=Path, help="Optional CSV export of sheet KLF10_network, header in row 3 of the workbook")
    args = parser.parse_args()
    check(Path(__file__).resolve().parents[2] / "figures/liver/source", args.network)
