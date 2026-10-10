"""Export corrected continuous edge functions and deterministic fixed-density networks."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

from stage2.sde_model import deterministic_top_fraction, score_from_parameter_archive

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from chronoregnet_runtime.progress import add_progress_arguments, build_reporter
from chronoregnet_runtime.execution import guarded_stage, mark_started


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--parameters", type=Path, required=True)
    p.add_argument("--skeleton", type=Path, required=True); p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--unit_metadata",type=Path,required=True,help="unit input/unit_metadata.json")
    p.add_argument("--score_type",choices=("raw_rms","dictys_rms","stationary_rms"),default="dictys_rms")
    p.add_argument("--sparsity_rates",type=float,nargs="+",default=(.005,.01,.02))
    p.add_argument("--curve_sparsity_rate",type=float,default=.01)
    p.add_argument("--trusted-legacy-object-arrays", action="store_true",
                   help="Enable pickle for trusted historical skeleton name arrays")
    add_progress_arguments(p)
    a = p.parse_args()
    export(a)


@guarded_stage("a.output_dir", "Stage2 edge export")
def export(a):
    rates = sorted(set(a.sparsity_rates))
    for rate in [*rates, a.curve_sparsity_rate]:
        if not np.isfinite(rate) or not 0 < rate <= 1:
            raise ValueError("sparsity rates must be finite and satisfy 0 < rate <= 1")
    if not rates:
        raise ValueError("at least one sparsity rate is required")
    trusted_legacy = bool(getattr(a, "trusted_legacy_object_arrays", False))
    input_paths = {"parameters": a.parameters, "skeleton": a.skeleton,
                   "unit_metadata": a.unit_metadata}
    input_sha256 = {key: _sha256(path) for key, path in input_paths.items()}
    with np.load(a.parameters) as archive:
        z = {key: archive[key] for key in archive.files}
    try:
        with np.load(a.skeleton, allow_pickle=trusted_legacy) as archive:
            sk = {key: archive[key] for key in ('tf_names', 'gene_names')}
    except ValueError as exc:
        if not trusted_legacy and "Object arrays cannot be loaded" in str(exc):
            raise ValueError(
                "Skeleton name axes contain object arrays. Use only trusted files and "
                "explicitly pass --trusted-legacy-object-arrays for legacy inputs."
            ) from exc
        raise
    object_name_axes = any(sk[key].dtype.hasobject for key in ('tf_names', 'gene_names'))
    if not {'tf_names', 'gene_names'}.issubset(z):
        raise ValueError("parameter archive lacks verified name axes; legacy results require separate provenance review")
    if not all(np.array_equal(z[key], sk[key].astype(str)) for key in ('tf_names', 'gene_names')):
        raise ValueError("parameter and skeleton TF/gene axes differ")
    unit=json.loads(a.unit_metadata.read_text(encoding="utf-8"))
    cell_type,condition=str(unit["cell_type"]),str(unit["condition"])
    ki = z["edge_tf_indices"].astype(int); gi = z["edge_gene_indices"].astype(int)
    b0 = z["beta_e0"]; bc = z["fourier_cos"]; bs = z["fourier_sin"]
    peak = np.mod(np.arctan2(bs, bc), 2*np.pi)
    scores = score_from_parameter_archive(z); score = scores[a.score_type]
    tf = sk["tf_names"].astype(str); gene = sk["gene_names"].astype(str)
    corrected = scores["dictys_coefficients"]
    formula = np.asarray([
        f"{a0:.17g} + ({ac:.17g})*cos(theta) + ({as_:.17g})*sin(theta)"
        for a0, ac, as_ in zip(b0, bc, bs)
    ])
    frame = pd.DataFrame({"cell_type":cell_type,"condition":condition,
        "edge_index":np.arange(len(ki)),"tf":tf[ki],"target":gene[gi],
        "beta0":b0,"beta_cos":bc,"beta_sin":bs,"peak_phase_rad":peak,
        "peak_phase_hour":peak*24/(2*np.pi),"raw_rms":scores["raw_rms"],
        "dictys_factor":scores["dictys_factor"],"dictys_beta0":corrected[:,0],
        "dictys_beta_cos":corrected[:,1],"dictys_beta_sin":corrected[:,2],
        "dictys_rms":scores["dictys_rms"],"stationary_rms":scores["stationary_rms"],
        "function":formula})
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        raise FileExistsError("edge exports already exist; use a new output directory")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    mark_started(a.output_dir)
    reporter=build_reporter(a,a.output_dir,device=sys.platform,step_total=3)
    reporter.start_step(1,"Stage2 edge input check",message="verified parameter and skeleton axes")
    reporter.complete_step(f"candidate edges={len(ki)}; score={a.score_type}")
    reporter.start_step(2,"Stage2 continuous edge export",total=len(rates),
                        message="writing all candidates and fixed-density selections")
    frame.to_csv(a.output_dir/"continuous_edges_all_candidates.csv",index=False)
    masks={}; selected_counts={}
    for position,rate in enumerate(rates,start=1):
        keep=deterministic_top_fraction(score,rate); key=f"p{rate:g}"
        masks[key]=keep; selected_counts[key]=int(keep.sum())
        selected=frame.loc[keep].copy(); selected["selection_score_type"]=a.score_type
        selected["selection_score"]=score[keep]; selected["sparsity_rate"]=rate
        selected.to_csv(a.output_dir/f"selected_edges_{key}.csv",index=False)
        reporter.update(position,message=f"exported sparsity rate={rate:g}")
    curve_keep=deterministic_top_fraction(score,a.curve_sparsity_rate)
    selected_index=np.flatnonzero(curve_keep)
    curve_theta=np.linspace(0.0,2*np.pi,96,endpoint=False)
    curve_weight=(b0[selected_index,None]
                  +bc[selected_index,None]*np.cos(curve_theta)[None,:]
                  +bs[selected_index,None]*np.sin(curve_theta)[None,:])
    curve=pd.DataFrame({
        "cell_type":cell_type,"condition":condition,
        "edge_index":np.repeat(selected_index,96),
        "tf":np.repeat(tf[ki[selected_index]],96),
        "target":np.repeat(gene[gi[selected_index]],96),
        "grid_index":np.tile(np.arange(96),len(selected_index)),
        "phase_rad":np.tile(curve_theta,len(selected_index)),
        "phase_hour":np.tile(curve_theta*24/(2*np.pi),len(selected_index)),
        "weight":curve_weight.reshape(-1),
    })
    curve.to_csv(a.output_dir/"selected_edge_curves_96.csv",index=False)
    snapshot_hour=np.arange(24,dtype=float)
    snapshot_theta=snapshot_hour*2*np.pi/24
    snapshot_weight=(b0[selected_index,None]
                     +bc[selected_index,None]*np.cos(snapshot_theta)[None,:]
                     +bs[selected_index,None]*np.sin(snapshot_theta)[None,:])
    snapshots=pd.DataFrame({
        "cell_type":cell_type,"condition":condition,
        "edge_index":np.repeat(selected_index,24),
        "tf":np.repeat(tf[ki[selected_index]],24),
        "target":np.repeat(gene[gi[selected_index]],24),
        "ZT":np.tile(snapshot_hour.astype(int),len(selected_index)),
        "phase_rad":np.tile(snapshot_theta,len(selected_index)),
        "weight":snapshot_weight.reshape(-1),
    })
    snapshots.to_csv(a.output_dir/"selected_edge_snapshots_ZT00_ZT23.csv",index=False)
    np.savez_compressed(a.output_dir/"continuous_edge_functions.npz",
        edge_tf_indices=ki,edge_gene_indices=gi,beta0=b0,beta_cos=bc,beta_sin=bs,
        peak_phase_rad=peak,raw_rms=scores["raw_rms"],dictys_factor=scores["dictys_factor"],
        dictys_rms=scores["dictys_rms"],stationary_rms=scores["stationary_rms"],**masks)
    if input_sha256 != {key: _sha256(path) for key, path in input_paths.items()}:
        raise RuntimeError("Export inputs changed during processing")
    (a.output_dir/"export_meta.json").write_text(json.dumps({
        "formula":"numeric beta0 + numeric beta_cos*cos(theta) + numeric beta_sin*sin(theta)",
        "curve_weight_scale":"raw coefficients on standardized corrected TF expression; not Dictys-scale weights",
        "phase_axis":"ClockVAE inferred phase in hours; ZT-labelled snapshots are phase-grid evaluations",
        "score_type":a.score_type,"selection_rule":"deterministic top fraction within pruned candidate mask",
        "sparsity_rates":a.sparsity_rates,"n_candidate":len(score),
        "n_selected":selected_counts,"curve_sparsity_rate":a.curve_sparsity_rate,
        "curve_grid_points":96,"snapshot_hours":list(range(24)),
        "cell_type":cell_type,"condition":condition,
        "input_sha256":input_sha256,
        "trusted_legacy_object_arrays":trusted_legacy,
        "object_name_axes_loaded":object_name_axes},
        indent=2),encoding="utf-8")
    reporter.complete_step("continuous functions and snapshots written")
    reporter.start_step(3,"Stage2 edge output check",message="export metadata written")
    reporter.complete_step("edge export complete")
    reporter.complete("Stage2 edge export completed")

if __name__ == "__main__": main()
