"""Frozen mouse pathway parsers and ORA statistics used by our selected analysis."""
from __future__ import annotations
import gzip
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import numpy as np
DATABASE_FILES = {
    "GO_BP": ["go-basic.obo", "mgi.gaf.gz"],
    "KEGG": ["kegg_mmu_pathways.tsv", "kegg_mmu_gene_pathway.tsv", "Mus_musculus.gene_info.gz"],
    "Reactome": ["NCBI2Reactome_All_Levels.txt", "Mus_musculus.gene_info.gz"],
    "WikiPathways": ["wikipathways-20260810-gmt-Mus_musculus.gmt", "Mus_musculus.gene_info.gz"],
}
def bh(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result

def parse_gene_info(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    gene_to_symbol: dict[str, str] = {}
    synonym_to_symbol: dict[str, str] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = next(handle).rstrip("\n").lstrip("#").split("\t")
        index = {name: position for position, name in enumerate(header)}
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            gene_id = fields[index["GeneID"]]
            symbol = fields[index["Symbol"]]
            gene_to_symbol[gene_id] = symbol
            synonym_to_symbol[symbol.casefold()] = symbol
            synonyms = fields[index["Synonyms"]]
            if synonyms != "-":
                for synonym in synonyms.split("|"):
                    synonym_to_symbol.setdefault(synonym.casefold(), symbol)
    return gene_to_symbol, synonym_to_symbol

def parse_go(obo_path: Path, gaf_path: Path) -> tuple[dict[str, tuple[str, set[str]]], dict[str, str]]:
    names: dict[str, str] = {}
    namespaces: dict[str, str] = {}
    parents: dict[str, set[str]] = defaultdict(set)
    current: dict[str, object] = {}

    def finish() -> None:
        term_id = current.get("id")
        if not isinstance(term_id, str):
            return
        if current.get("obsolete"):
            return
        names[term_id] = str(current.get("name", term_id))
        namespaces[term_id] = str(current.get("namespace", ""))
        parents[term_id].update(current.get("parents", set()))

    data_version = "unknown"
    with obo_path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line.startswith("data-version:"):
                data_version = line.split(":", 1)[1].strip()
            if line == "[Term]":
                finish()
                current = {"parents": set(), "obsolete": False}
            elif not current:
                continue
            elif line.startswith("id: GO:"):
                current["id"] = line.split("id:", 1)[1].strip()
            elif line.startswith("name:"):
                current["name"] = line.split("name:", 1)[1].strip()
            elif line.startswith("namespace:"):
                current["namespace"] = line.split("namespace:", 1)[1].strip()
            elif line.startswith("is_a:"):
                current["parents"].add(line.split()[1])
            elif line.startswith("relationship: part_of"):
                current["parents"].add(line.split()[2])
            elif line == "is_obsolete: true":
                current["obsolete"] = True
        finish()

    @lru_cache(maxsize=None)
    def ancestors(term_id: str) -> frozenset[str]:
        result = {term_id}
        for parent in parents.get(term_id, set()):
            if parent in names:
                result.update(ancestors(parent))
        return frozenset(result)

    direct: dict[str, set[str]] = defaultdict(set)
    gaf_date = "unknown"
    with gzip.open(gaf_path, "rt", encoding="utf-8") as handle:
        for raw in handle:
            if raw.startswith("!date-generated:"):
                gaf_date = raw.split(":", 1)[1].strip()
            if raw.startswith("!"):
                continue
            fields = raw.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[8] != "P" or "NOT" in fields[3].split("|"):
                continue
            direct[fields[2]].add(fields[4])
    term_genes: dict[str, set[str]] = defaultdict(set)
    for gene, terms in direct.items():
        expanded: set[str] = set()
        for term_id in terms:
            if namespaces.get(term_id) == "biological_process":
                expanded.update(
                    ancestor
                    for ancestor in ancestors(term_id)
                    if namespaces.get(ancestor) == "biological_process"
                )
        for term_id in expanded:
            term_genes[term_id].add(gene)
    parsed = {
        term_id: (names.get(term_id, term_id), genes)
        for term_id, genes in term_genes.items()
    }
    return parsed, {"ontology_data_version": data_version, "gaf_date_generated": gaf_date}

def parse_kegg(
    pathway_path: Path,
    link_path: Path,
    gene_to_symbol: dict[str, str],
) -> tuple[dict[str, tuple[str, set[str]]], dict[str, str]]:
    names: dict[str, str] = {}
    with pathway_path.open(encoding="utf-8") as handle:
        for line in handle:
            pathway_id, name = line.rstrip("\n").split("\t", 1)
            names[pathway_id] = name.replace(" - Mus musculus (house mouse)", "")
    genes: dict[str, set[str]] = defaultdict(set)
    with link_path.open(encoding="utf-8") as handle:
        for line in handle:
            gene_id, pathway_id = line.rstrip("\n").split("\t")
            symbol = gene_to_symbol.get(gene_id.split(":", 1)[1])
            pathway_id = pathway_id.split(":", 1)[1]
            if symbol and pathway_id in names:
                genes[pathway_id].add(symbol)
    parsed = {term_id: (names[term_id], values) for term_id, values in genes.items()}
    return parsed, {"release": "KEGG REST snapshot downloaded at analysis time"}

def parse_reactome(
    path: Path, gene_to_symbol: dict[str, str]
) -> tuple[dict[str, tuple[str, set[str]]], dict[str, str]]:
    names: dict[str, str] = {}
    genes: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6 or fields[5] != "Mus musculus":
                continue
            symbol = gene_to_symbol.get(fields[0])
            if not symbol:
                continue
            names[fields[1]] = fields[3].strip()
            genes[fields[1]].add(symbol)
    return {term_id: (names[term_id], values) for term_id, values in genes.items()}, {
        "release": "Reactome current snapshot downloaded at analysis time",
        "species_filter": "Mus musculus",
    }

def parse_wikipathways(
    path: Path, gene_to_symbol: dict[str, str]
) -> tuple[dict[str, tuple[str, set[str]]], dict[str, str]]:
    terms: dict[str, tuple[str, set[str]]] = {}
    release = "unknown"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                continue
            pieces = fields[0].split("%")
            name = pieces[0]
            term_id = pieces[2] if len(pieces) > 2 else fields[1].rsplit("/", 1)[-1]
            if len(pieces) > 1:
                release = pieces[1]
            symbols = {gene_to_symbol[value] for value in fields[2:] if value in gene_to_symbol}
            terms[term_id] = (name, symbols)
    return terms, {"release": release}

def load_databases(database_dir: Path) -> tuple[dict[str, dict[str, tuple[str, set[str]]]], dict[str, object]]:
    missing = [
        name
        for names in DATABASE_FILES.values()
        for name in names
        if not (database_dir / name).exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing frozen database files: {sorted(set(missing))}")
    gene_to_symbol, _ = parse_gene_info(database_dir / "Mus_musculus.gene_info.gz")
    go, go_meta = parse_go(database_dir / "go-basic.obo", database_dir / "mgi.gaf.gz")
    kegg, kegg_meta = parse_kegg(
        database_dir / "kegg_mmu_pathways.tsv",
        database_dir / "kegg_mmu_gene_pathway.tsv",
        gene_to_symbol,
    )
    reactome, reactome_meta = parse_reactome(
        database_dir / "NCBI2Reactome_All_Levels.txt", gene_to_symbol
    )
    wikipathways, wp_meta = parse_wikipathways(
        database_dir / "wikipathways-20260810-gmt-Mus_musculus.gmt", gene_to_symbol
    )
    databases = {
        "GO_BP": go,
        "KEGG": kegg,
        "Reactome": reactome,
        "WikiPathways": wikipathways,
    }
    metadata = {
        "GO_BP": go_meta,
        "KEGG": kegg_meta,
        "Reactome": reactome_meta,
        "WikiPathways": wp_meta,
    }
    return databases, metadata

def odds_ratio(k: int, n: int, K: int, N: int) -> float:
    return ((k + 0.5) * (N - K - n + k + 0.5)) / (
        (n - k + 0.5) * (K - k + 0.5)
    )
