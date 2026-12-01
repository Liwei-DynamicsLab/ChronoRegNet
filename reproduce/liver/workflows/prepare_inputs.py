"""Rebuild the selected 99-seed/1,901-background liver input from registered raw data."""
from __future__ import annotations
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from common import CONFIGS, dump as write_json, record, require_new_output, verify, verify_registry

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def check(args):
    sources = verify_registry(args.snapshot_root, CONFIGS / "runtime_files.json")
    expected = json.loads((CONFIGS / "preparation_inputs.json").read_text())
    inputs = [verify(getattr(args, key), value) for key, value in expected.items()]
    return {"status":"PREPARATION_INPUTS_CHECKED", "inputs":inputs,"sources":sources,"model_executed":False}

def build(args):
    import anndata as ad
    import h5py
    from scipy import sparse
    status = check(args)
    output = args.output
    require_new_output(output)
    helper = load(args.snapshot_root / "stage1/prepare_liver_hdf5_input.py", "liver_preparation")
    selection = load(args.snapshot_root / "stage1/seed_selection.py", "liver_seed_selection")
    candidate_path, raw_path, tss_path = args.candidates, args.raw_h5, args.tss_bed
    output.mkdir(parents=True)
    obs = pd.read_csv(args.cohort, index_col=0)
    require(obs.index.is_unique and len(obs) == 20753, "Frozen cohort changed")
    require(set(obs["split"]) == {"train", "val"}, "Unexpected frozen split")
    require(obs["group"].str.startswith("WT").all() and (obs["condition_id"] == 0).all(), "Non-WT cell")
    require(np.array_equal(obs["global_idx"], np.arange(len(obs))), "Frozen row indices differ")
    train_mask = obs["split"].to_numpy() == "train"
    require(int(train_mask.sum()) == 10380, "Frozen training cohort changed")
    tss = helper.load_tss(tss_path)
    with h5py.File(raw_path, "r") as handle:
        matrix = handle["matrix"]
        barcodes = helper._decode(matrix["barcodes"][:])
        barcode_index = {name: index for index, name in enumerate(barcodes)}
        cell_columns = np.array([barcode_index[name] for name in obs.index], dtype=np.int64)
        require((np.diff(cell_columns) > 0).all(), "Frozen cells do not match raw H5 order")
        feature_names = helper._decode(matrix["features/name"][:])
        feature_types = np.array(helper._decode(matrix["features/feature_type"][:]))
        rna_rows = np.flatnonzero(feature_types == "Gene Expression")
        peak_rows = np.flatnonzero(feature_types == "Peaks")
        rna, genes, _ = helper.aggregate_gene_symbols(
            helper.extract_cells_features(matrix, cell_columns, rna_rows, len(rna_rows), 256, "Full RNA"),
            [feature_names[index] for index in rna_rows],
        )
        require(len(genes) == 32245, "Full RNA symbol axis changed")
        candidates = selection.load_candidates(candidate_path)
        require(len(candidates) == 104, "Expected the reviewed 104 candidates")
        seeds, audit, contract = selection.select_seed_genes(
            rna, genes, train_mask, forced_genes=helper.ANCHOR_GENES,
            force_core_genes=False, candidate_path=candidate_path,
            min_detection_fraction=0.01, min_mean_count=0.0, eligible_genes=set(tss["gene"]),
        )
        n_background = 2000 - len(seeds)
        require(n_background > 0, "Seed pool exceeds the input budget")
        contract.update(n_hvg=n_background, total_features=2000, selection_seed=42,
                        reported_phases_used_as_priors=False, cell_type_coverage_is_selection_gate=False)
        rna_log = helper.log_normalize(rna)
        panel, feature_audit = helper.select_feature_axis(
            rna_log, genes, train_mask, set(tss["gene"]), n_background, 10, seeds,
        )
        indices = {gene: index for index, gene in enumerate(genes)}
        selected_columns = [indices[gene] for gene in panel]
        raw_rna = rna[:, selected_columns].tocsr().astype(np.float32)
        rna_target = rna_log[:, selected_columns].toarray().astype(np.float32)
        np.save(output / "rna_full_library.npy", np.asarray(rna.sum(axis=1)).ravel())
        by_ct = []
        for ct in helper.CELL_TYPE_ORDER:
            mask = train_mask & (obs["celltype"].to_numpy() == ct)
            for item in audit.to_dict("records"):
                count = int((rna[mask, indices[item["matched_gene"]]] > 0).sum()) if item["matched_gene"] else 0
                by_ct.append(dict(gene=item["matched_gene"] or item["gene"], cell_type=ct, train_cells=int(mask.sum()),
                                  detected_cells=count, detection_fraction=count / int(mask.sum()), retained=item["retained"]))
        del rna, rna_log
        peaks = helper.parse_canonical_peaks(feature_names, peak_rows)
        mapping, map_audit = helper.build_peak_gene_map(peaks, tss, panel, 500000, 100000.0, seeds)
        require((map_audit["n_mapped_peaks"] > 0).all(), "A selected feature lacks real peak support")
        activity = helper.stream_gene_activity(matrix, cell_columns, peaks["h5_feature_row"].to_numpy(), mapping, 256)

    rna_scaled, rna_mean, rna_scale = helper.standardize_from_train(rna_target, train_mask)
    atac_target = helper.dense_log_normalize(activity)
    atac_scaled, atac_mean, atac_scale = helper.standardize_from_train(atac_target, train_mask)
    for array in [rna_scaled, atac_scaled, rna_target, atac_target, activity]:
        require(np.isfinite(array).all(), "Non-finite input")
    require((rna_target >= 0).all() and (atac_target >= 0).all(), "Negative reconstruction target")
    require(panel[:len(seeds)] == seeds and len(set(panel)) == 2000, "Feature axis differs from seed contract")
    adata = ad.AnnData(raw_rna, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(panel, name="gene")))
    adata.var["is_anchor"] = adata.var_names.isin(seeds)
    adata.obsm["X_rna_hvg"] = raw_rna.toarray().astype(np.float32)
    adata.obsm["X_atac_raw"] = activity
    adata.obsm["X_rna_scaled"] = rna_scaled
    adata.obsm["X_atac_scaled"] = atac_scaled
    adata.obsm["X_rna_target"] = rna_target
    adata.obsm["X_atac_target"] = atac_target
    adata.uns["stage1_input_contract"] = {
        "schema_version": "1.0", "cohort": "registered WT liver six-ZT cells",
        "feature_order": f"{len(seeds)} expression-filtered seeds then {n_background} training-only HVGs",
        "seed_min_detection_fraction": 0.01, "hvg_and_scaler_fit": "training cells only",
        "RNA_normalization": "full 32245-gene library, log1p(10000*count/library), then subset",
        "ATAC_normalization": "selected-feature gene-activity library, then log1p and training-only standardization",
        "reconstruction_target_contract": "log1p_library_normalized_nonnegative",
        "condition_semantics": "WT=0; sample ZT is collection metadata, not single-cell ground truth",
        "authoritative_replacement_authorized": False,
    }
    h5ad_path = output / "adata_stage1_real_liver_wt_v1.h5ad"
    adata.write_h5ad(h5ad_path, compression="gzip")
    shutil.copy2(args.cohort, output / "cell_metadata.csv")
    pd.Series(panel).to_csv(output / "gene_names.txt", header=False, index=False)
    pd.Series(seeds).to_csv(output / "seed_genes.txt", header=False, index=False)
    audit.to_csv(output / "seed_selection_audit.csv", index=False)
    pd.DataFrame(by_ct).to_csv(output / "seed_detection_by_cell_type.csv", index=False)
    feature_audit.to_csv(output / "feature_selection_audit.csv", index=False)
    map_audit.to_csv(output / "peak_gene_map_audit.csv", index=False)
    peaks.to_csv(output / "canonical_liver_peaks.csv", index=False)
    sparse.save_npz(output / "peak_gene_map.npz", mapping)
    np.save(output / "n_marker.npy", np.int64(len(seeds)))
    np.save(output / "train_idx.npy", np.flatnonzero(train_mask))
    np.save(output / "val_idx.npy", np.flatnonzero(~train_mask))
    np.savez_compressed(output / "training_only_scalers.npz", rna_mean=rna_mean, rna_scale=rna_scale,
                        gene_activity_mean=atac_mean, gene_activity_scale=atac_scale)
    write_json(output / "seed_selection.json", contract)
    write_json(output / "ct_mapping.json", {str(name): int(code) for name, code in obs[["celltype", "ct_label"]].drop_duplicates().itertuples(index=False, name=None)})
    model_config = dict(species="mouse", n_celltypes=7, n_conditions=1,
                        anchor_genes_override=seeds, n_hvg_override=n_background,
                        n_marker=len(seeds), n_genes=2000,
                        reconstruction_target_contract="log1p_library_normalized_nonnegative",
                        resume_old_checkpoint=False, training_started=False)
    write_json(output / "model_input_config.json", model_config)
    require(len(seeds) == 99 and n_background == 1901, "Selected feature contract changed")
    status.update(status="PREPARED_PENDING_NUMERIC_AND_VISUAL_REVIEW", cells=len(obs), genes=2000,
                  seeds=len(seeds), background_genes=n_background,
                  outputs=[record(path) for path in sorted(output.iterdir()) if path.is_file()])
    write_json(output / "preparation_manifest.json", status)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot-root", "raw-h5", "tss-bed", "cohort", "candidates"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        if args.output is None:
            parser.error("--run requires --output")
        build(args)
    else:
        print(json.dumps(check(args), indent=2))

if __name__ == "__main__":
    main()
