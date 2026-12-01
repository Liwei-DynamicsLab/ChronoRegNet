"""Check the selected liver GRN handoff and launch one explicitly selected cell type."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import CONFIGS, dump, record, require_new_output, verify_registry

CELL_TYPES = {"Endothelial":"Endothelial", "Fibroblasts":"Fibroblasts", "Hep.CV":"Hep_CV",
              "Hep.PV":"Hep_PV", "Kupffer cells":"Kupffer_cells"}
PARAMETERS = dict(phase_unit="radians", jitter_sigma=.1, candidate_prior="A_kg_raw", candidate_top_k=20,
                  ridge_lambda=0., group_lambda=10., n_forward=3, min_phase_gap=np.pi/12,
                  max_phase_gap=np.pi/2, phase_kernel=10., pca_components=16, pca_max_features=512,
                  ot_anchors=24, ot_epsilon=.1, ot_tolerance=1e-6, ot_max_iter=1000,
                  ot_empty_source_policy="skip_record", variance_floor=1e-6, epochs=500, lr=.001,
                  batch_size=256, gene_chunk_size=16, seed=2026, checkpoint_interval=1, log_interval=1)


def check_forward_support(phase: np.ndarray) -> dict:
    missing = 0
    for start in range(0, len(phase), 128):
        gap = np.mod(phase[None, :] - phase[start:start+128, None], 2*np.pi)
        missing += int((~((gap >= np.pi/12) & (gap <= np.pi/2)).any(axis=1)).sum())
    if missing:
        raise ValueError(f"{missing} sources lack forward support: the selected historical OT domain does not apply")
    return {"sources":len(phase), "sources_without_destination":missing}


def check(args) -> dict:
    inputs = verify_registry(args.input, CONFIGS / "stage2_input_files.json")
    skeletons = verify_registry(args.skeletons, CONFIGS / "skeleton_files.json")
    knn = verify_registry(args.knn, CONFIGS / "knn_input_files.json")
    expression = np.load(args.input / "observation/expr_final.npy", mmap_mode="r")
    genes = np.load(args.input / "gene_names.npy", allow_pickle=False)
    phase = np.load(args.input / "phase_radians.npy", allow_pickle=False)
    ct = np.load(args.input / "cell_type.npy", allow_pickle=False).astype(str)
    condition = np.load(args.input / "condition.npy", allow_pickle=False).astype(str)
    ids = np.load(args.input / "cell_ids.npy", allow_pickle=False).astype(str)
    if expression.shape != (20753,16437) or len(genes) != 16437 or len(set(ids)) != 20753:
        raise ValueError("Selected observation axes differ")
    if set(condition) != {"WT"} or len(phase) != 20753 or not np.isfinite(phase).all():
        raise ValueError("Selected phase/condition contract differs")
    if not np.array_equal(ids, np.array((args.knn / "cell_ids.txt").read_text().splitlines())):
        raise ValueError("KNN membership is not bound to the observation cell axis")
    order = sorted(set(zip(ct,condition)))
    position = order.index((args.cell_type,"WT"))
    expected_seed = 2027 + list(CELL_TYPES).index(args.cell_type)
    if PARAMETERS["seed"]+position != expected_seed:
        raise ValueError("Unit ordering would change the accepted random seed")
    support = check_forward_support(phase[ct == args.cell_type])
    return {"status":"STAGE2_INPUTS_AND_PARAMETERS_CHECKED", "inputs":inputs, "skeletons":skeletons,
            "knn":knn, "cell_type":args.cell_type, "effective_seed":expected_seed, "parameters":PARAMETERS,
            "forward_support":support, "model_executed":False,
            "primary_checkpoint":"latest.pt at epoch 500", "diagnostic_checkpoint":"best_train_nll.pt",
            "compatibility":"Selected inputs satisfy the historical full-source OT domain. New diagnostics and identity guards do not replace historical evidence."}


def command(args, handoff: Path) -> list[str]:
    files = {"rna_expression":"observation/expr_final.npy", "gene_names":"gene_names.npy",
             "phase":"phase_radians.npy", "phase_kappa":"phase_kappa.npy", "cell_type":"cell_type.npy",
             "condition":"condition.npy", "batch":"batch.npy", "cell_ids":"cell_ids.npy",
             "log_library_size":"observation/log_library_size.npy", "keep_mask":"observation/keep_mask.npy"}
    cmd = [sys.executable,"-m","chronoregnet.circagrn.run_stage2"]
    for key,name in files.items():
        cmd += ["--"+key,str(args.input/name)]
    cmd += ["--skeleton",str(args.skeletons/CELL_TYPES[args.cell_type]/"skeleton_integrated.npz"),
            "--transfer_manifest",str(handoff/"transfer_manifest.json"), "--output_root",str(args.output),
            "--only_cell_type",args.cell_type,"--only_condition","WT","--device",args.compute]
    for key,value in PARAMETERS.items():
        cmd += ["--"+key,str(value)]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input","knn","skeletons"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--cell-type",choices=list(CELL_TYPES),required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--compute",default="cuda")
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    result = check(args)
    if args.report:
        dump(args.report,result)
    if not args.run:
        print(json.dumps(result,indent=2))
        return
    if args.output is None:
        parser.error("--run requires --output")
    require_new_output(args.output)
    handoff = args.output.with_name(args.output.name + "_handoff")
    require_new_output(handoff)
    if args.compute.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; no fallback or training was started")
    handoff.mkdir(parents=True)
    neighbor = handoff / "knn_neighbor_idx.npy"
    shutil.copy2(args.knn / "knn_neighbor_idx_sum.npy",neighbor)
    files = {Path(row["path"]).name:row for row in result["inputs"]}
    skeleton = args.skeletons/CELL_TYPES[args.cell_type]/"skeleton_integrated.npz"
    files[skeleton.name] = record(skeleton)
    files[neighbor.name] = record(neighbor)
    dump(handoff/"transfer_manifest.json",dict(status="PASS",files=files,
         interpretation="Selected input bytes and explicit source-cell membership; not a model-result acceptance"))
    dump(handoff/"launch.json",dict(command=command(args,handoff),scientific_contract=result))
    subprocess.run(command(args,handoff),check=True)


if __name__ == "__main__":
    main()
