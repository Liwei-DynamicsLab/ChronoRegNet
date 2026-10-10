"""Audited MEME/FIMO execution for the motif-scan prior provider."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .util import atomic_json, axis_digest, sha256_file


def _meme_parts(path: Path) -> tuple[list[str], list[list[str]]]:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    first = next((i for i, line in enumerate(lines) if line.startswith("MOTIF ")), len(lines))
    header = lines[:first]
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines[first:]:
        if line.startswith("MOTIF "):
            if current:
                blocks.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return header, blocks


def _motif_header(block: list[str]) -> tuple[str, str]:
    tokens = block[0].strip().split(maxsplit=2)
    motif_id = tokens[1]
    motif_alt = tokens[2] if len(tokens) > 2 else motif_id
    return motif_id, motif_alt


def _explicit_mapping(path: Path | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    table = pd.read_csv(path)
    if not {"motif_id", "tf"}.issubset(table.columns):
        raise ValueError("motif_to_tf_map must contain motif_id and tf columns")
    result: dict[str, list[str]] = {}
    for motif_id, group in table.groupby("motif_id", sort=False):
        values = list(dict.fromkeys(group["tf"].astype(str)))
        result[str(motif_id)] = values
    return result


def filter_meme(
    source: Path,
    tf_names: np.ndarray,
    destination: Path,
    *,
    mapping_csv: Path | None = None,
) -> tuple[dict[str, list[str]], dict[str, object]]:
    """Filter a MEME library and return an explicit motif-id to TF mapping."""

    header, blocks = _meme_parts(source)
    explicit = _explicit_mapping(mapping_csv)
    tf_by_fold = {name.casefold(): str(name) for name in tf_names}
    kept: list[list[str]] = []
    mapping: dict[str, list[str]] = {}
    matched_tfs: set[str] = set()
    for block in blocks:
        motif_id, motif_alt = _motif_header(block)
        candidates = explicit.get(motif_id, explicit.get(motif_alt, []))
        if not candidates:
            inferred = tf_by_fold.get(motif_alt.casefold())
            if inferred is not None:
                candidates = [inferred]
        resolved = [tf_by_fold[value.casefold()] for value in candidates
                    if value.casefold() in tf_by_fold]
        resolved = list(dict.fromkeys(resolved))
        if not resolved:
            continue
        kept.append(block)
        mapping[motif_id] = resolved
        mapping[motif_alt] = resolved
        matched_tfs.update(resolved)
    if not kept:
        raise ValueError("the motif library and mapping matched no retained TF")
    with destination.open("w", encoding="utf-8", newline="") as handle:
        handle.writelines(header)
        for block in kept:
            handle.writelines(block)
    audit = {
        "source_motifs": len(blocks),
        "retained_motifs": len(kept),
        "retained_tfs": len(matched_tfs),
        "matched_tf_names": sorted(matched_tfs, key=lambda x: list(tf_names).index(x)),
        "unmatched_tf_names": [str(x) for x in tf_names if str(x) not in matched_tfs],
        "mapping_mode": "explicit_csv" if mapping_csv is not None else "exact_motif_alt_id",
    }
    return mapping, audit


def write_peak_fasta(
    peaks,
    genome_fasta: Path,
    output_dir: Path,
    *,
    bedtools: str,
) -> tuple[Path, Path]:
    if shutil.which(bedtools) is None:
        raise EnvironmentError(f"bedtools executable not found: {bedtools}")
    bed = output_dir / "peaks.bed"
    peaks[["chrom", "start", "end", "peak"]].to_csv(
        bed, sep="\t", header=False, index=False
    )
    raw = output_dir / ".peaks.raw.fa"
    clean = output_dir / "peaks.fa"
    completed = subprocess.run(
        [bedtools, "getfasta", "-name", "-fi", str(genome_fasta), "-bed", str(bed), "-fo", str(raw)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"bedtools getfasta failed: {completed.stderr[-1000:]}")
    headers: list[str] = []
    with raw.open("r", encoding="utf-8") as source, clean.open("w", encoding="utf-8") as target:
        for line in source:
            if line.startswith(">"):
                name = line[1:].strip().split("::", 1)[0]
                headers.append(name)
                target.write(f">{name}\n")
            else:
                target.write(line)
    raw.unlink(missing_ok=True)
    expected = peaks["peak"].astype(str).tolist()
    if headers != expected:
        raise ValueError("BED/FASTA peak name order is not exact")
    return bed, clean


def _split_meme(path: Path, motifs_per_chunk: int, directory: Path) -> list[Path]:
    header, blocks = _meme_parts(path)
    directory.mkdir(parents=True, exist_ok=True)
    chunks: list[Path] = []
    for start in range(0, len(blocks), motifs_per_chunk):
        chunk = directory / f"motif_chunk_{start // motifs_per_chunk:04d}.meme"
        with chunk.open("w", encoding="utf-8") as handle:
            handle.writelines(header)
            for block in blocks[start:start + motifs_per_chunk]:
                handle.writelines(block)
        chunks.append(chunk)
    return chunks


def _signature(
    filtered_meme: Path,
    peaks_bed: Path,
    genome_fasta: Path,
    genome_fai: Path,
    *,
    peak_fasta: Path,
    executable: Path,
    prescan_pvalue: float,
    motifs_per_chunk: int,
) -> tuple[str, dict[str, object]]:
    fasta_stat = genome_fasta.stat()
    manifest = {
        "signature_version": 2,
        "filtered_meme_sha256": sha256_file(filtered_meme),
        "peaks_bed_sha256": sha256_file(peaks_bed),
        "genome_fasta_path": str(genome_fasta.resolve()),
        "genome_fasta_size": int(fasta_stat.st_size),
        "genome_fasta_mtime_ns": int(fasta_stat.st_mtime_ns),
        "genome_fai_sha256": sha256_file(genome_fai),
        "peak_fasta_sha256": sha256_file(peak_fasta),
        "fimo_executable": str(executable.resolve()),
        "fimo_executable_sha256": sha256_file(executable),
        "prescan_pvalue": float(prescan_pvalue),
        "motifs_per_chunk": int(motifs_per_chunk),
    }
    encoded = json.dumps(manifest, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16], manifest


def run_fimo(
    filtered_meme: Path,
    peak_fasta: Path,
    peaks_bed: Path,
    genome_fasta: Path,
    genome_fai: Path,
    output_dir: Path,
    *,
    fimo: str,
    prescan_pvalue: float,
    motifs_per_chunk: int,
    retries: int,
) -> tuple[list[Path], dict[str, object]]:
    executable = shutil.which(fimo)
    if executable is None:
        raise EnvironmentError(f"FIMO executable not found: {fimo}")
    if not math.isfinite(prescan_pvalue) or not 0 < prescan_pvalue <= 1:
        raise ValueError("prescan_pvalue must be finite and in (0, 1]")
    for name, value in (("motifs_per_chunk", motifs_per_chunk), ("retries", retries)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    signature, manifest = _signature(
        filtered_meme, peaks_bed, genome_fasta, genome_fai,
        peak_fasta=peak_fasta, executable=Path(executable),
        prescan_pvalue=prescan_pvalue, motifs_per_chunk=motifs_per_chunk,
    )
    chunk_dir = output_dir / f"fimo_chunks_{signature}"
    chunks = _split_meme(filtered_meme, motifs_per_chunk, chunk_dir)
    manifest.update({"run_signature": signature, "n_chunks": len(chunks)})
    atomic_json(chunk_dir / "run_manifest.json", manifest)
    outputs: list[Path] = []
    for index, chunk in enumerate(chunks, start=1):
        output = chunk.with_suffix(".tsv")
        marker = output.with_suffix(".done.json")
        if marker.is_file():
            previous = json.loads(marker.read_text(encoding="utf-8"))
            if (previous.get("status") != "success"
                    or previous.get("run_signature") != signature
                    or not output.is_file()
                    or previous.get("output_bytes") != output.stat().st_size
                    or previous.get("output_sha256") != sha256_file(output)):
                raise ValueError(f"FIMO cache integrity check failed: {output}")
            outputs.append(output)
            print(f"FIMO chunk reused: {index}/{len(chunks)}", flush=True)
            continue
        last_error = ""
        for attempt in range(1, retries + 1):
            temporary = output.with_name(f".{output.name}.tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                completed = subprocess.run(
                    [executable, "--text", "--thresh", str(prescan_pvalue), str(chunk), str(peak_fasta)],
                    stdout=handle,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
            if completed.returncode == 0:
                os.replace(temporary, output)
                atomic_json(marker, {
                    "status": "success",
                    "run_signature": signature,
                    "attempt": attempt,
                    "output_bytes": output.stat().st_size,
                    "output_sha256": sha256_file(output),
                })
                break
            temporary.unlink(missing_ok=True)
            last_error = completed.stderr[-1000:]
        else:
            raise RuntimeError(f"FIMO failed after {retries} attempts for {chunk.name}: {last_error}")
        outputs.append(output)
        print(f"FIMO chunk complete: {index}/{len(chunks)}", flush=True)
    return outputs, manifest


def _fimo_rows(path: Path) -> Iterable[dict[str, str]]:
    header: list[str] | None = None
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if not line or line.startswith("#") and header is not None:
                continue
            values = line.lstrip("#").split("\t")
            if header is None:
                normalized = [value.strip() for value in values]
                if "sequence_name" not in normalized or "p-value" not in normalized:
                    continue
                header = normalized
                continue
            if len(values) != len(header):
                raise ValueError(f"malformed FIMO row: {path}")
            yield dict(zip(header, values))
    if header is None:
        raise ValueError(f"FIMO header not found: {path}")


def parse_fimo_chunks(
    paths: list[Path],
    motif_to_tfs: dict[str, list[str]],
    tf_names: np.ndarray,
    peak_names: np.ndarray,
    *,
    site_pvalue: float,
    logp_cap: float,
) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, object]]:
    if not math.isfinite(site_pvalue) or not 0 < site_pvalue <= 1:
        raise ValueError("site_pvalue must be finite and in (0, 1]")
    if not math.isfinite(logp_cap) or logp_cap <= 0:
        raise ValueError("logp_cap must be finite and positive")
    tf_index = {str(name): i for i, name in enumerate(tf_names)}
    peak_index = {str(name): i for i, name in enumerate(peak_names)}
    motif_matrix = sp.csr_matrix((len(tf_names), len(peak_names)), dtype=np.float32)
    score_matrix = sp.csr_matrix((len(tf_names), len(peak_names)), dtype=np.float32)
    rows_read = 0
    rows_kept = 0
    unknown_peaks = 0
    for chunk_number, path in enumerate(paths, start=1):
        best: dict[tuple[int, int], float] = {}
        for row in _fimo_rows(path):
            rows_read += 1
            try:
                pvalue = float(row["p-value"])
            except (KeyError, ValueError) as error:
                raise ValueError(f"invalid FIMO p-value: {path}") from error
            if not math.isfinite(pvalue) or not 0 <= pvalue <= 1:
                raise ValueError(f"invalid FIMO p-value: {path}")
            if not (0 <= pvalue <= site_pvalue):
                continue
            motif_id = row.get("motif_id", "")
            motif_alt = row.get("motif_alt_id", "")
            mapped = motif_to_tfs.get(motif_id, motif_to_tfs.get(motif_alt, []))
            peak = peak_index.get(row.get("sequence_name", ""))
            if peak is None:
                unknown_peaks += 1
                continue
            logp = min(-math.log10(max(pvalue, np.finfo(float).tiny)), logp_cap)
            for tf in mapped:
                key = (tf_index[tf], peak)
                if logp > best.get(key, -1.0):
                    best[key] = logp
            rows_kept += 1
        if best:
            row_indices = np.fromiter((key[0] for key in best), dtype=np.int32)
            col_indices = np.fromiter((key[1] for key in best), dtype=np.int32)
            scores = np.fromiter(best.values(), dtype=np.float32)
            chunk_score = sp.coo_matrix(
                (scores, (row_indices, col_indices)), shape=score_matrix.shape
            ).tocsr()
            chunk_binary = chunk_score.copy()
            chunk_binary.data[:] = 1.0
            score_matrix = score_matrix.maximum(chunk_score).tocsr()
            motif_matrix = motif_matrix.maximum(chunk_binary).tocsr()
        print(f"FIMO parse complete: {chunk_number}/{len(paths)}", flush=True)
    if unknown_peaks:
        raise ValueError(f"FIMO output contained {unknown_peaks} unknown peak names")
    motif_matrix.eliminate_zeros()
    score_matrix.eliminate_zeros()
    if motif_matrix.nnz == 0:
        raise ValueError("FIMO produced no TF-peak evidence at the primary threshold")
    return motif_matrix, score_matrix, {
        "fimo_rows_read": rows_read,
        "fimo_rows_at_primary_threshold": rows_kept,
        "tf_peak_pairs": int(motif_matrix.nnz),
        "site_pvalue": float(site_pvalue),
        "tf_axis_sha256": axis_digest(tf_names),
        "peak_axis_sha256": axis_digest(peak_names),
    }
