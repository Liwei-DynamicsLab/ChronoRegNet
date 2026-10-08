"""Block-bootstrap complete Module A/B refits with per-replicate checkpoint/resume."""
from __future__ import annotations
import argparse, hashlib, importlib, json, sys
from pathlib import Path
import numpy as np
from stage2.input_identity import verify_blocks
from stage2.sde_model import deterministic_top_fraction, score_from_parameter_archive

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from chronoregnet_runtime.execution import guarded_stage, mark_started
from chronoregnet_runtime.progress import add_progress_arguments, build_reporter

FIT_FIELDS = (
    "phase_unit", "jitter_sigma", "candidate_prior", "candidate_top_k", "ridge_lambda",
    "group_lambda", "n_forward", "min_phase_gap", "max_phase_gap", "phase_kernel",
    "pca_components", "pca_max_features", "ot_anchors", "ot_epsilon", "ot_tolerance",
    "ot_max_iter", "ot_empty_source_policy", "variance_floor", "lr", "batch_size",
    "gene_chunk_size",
)


def load_fit_config(path, args):
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = set(FIT_FIELDS) - config.keys()
    if missing or "target_total_epochs" not in config:
        raise ValueError(f"primary fit configuration is incomplete: {sorted(missing)}")
    for key in FIT_FIELDS:
        explicit = getattr(args, key)
        if explicit is not None and explicit != config[key]:
            raise ValueError(f"bootstrap {key} differs from the primary fit configuration")
        setattr(args, key, config[key])
    if args.epochs != config["target_total_epochs"]:
        raise ValueError("bootstrap epochs differ from the primary fit configuration")
    return {key: config[key] for key in FIT_FIELDS}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_run_identity(output, paths, config, resume):
    identity = dict(config=config, inputs=[dict(path=str(p.resolve()), sha256=file_hash(p)) for p in paths])
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record = output / "bootstrap_inputs.json"
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if not resume or saved["signature"] != signature:
            raise ValueError("bootstrap resume requires unchanged inputs, configuration and code")
    elif resume or (output.exists() and any(output.iterdir())):
        raise ValueError("bootstrap output has no verified resume identity")
    else:
        output.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(dict(signature=signature, **identity), indent=2), encoding="utf-8")


def phase_statistics(coefficients):
    amplitude = np.hypot(coefficients[:, :, 1], coefficients[:, :, 2])
    valid = amplitude > 0
    phase = np.arctan2(coefficients[:, :, 2], coefficients[:, :, 1])
    count = valid.sum(axis=0)
    resultant = np.full(count.shape, np.nan, dtype=float)
    np.divide(np.abs(np.sum(np.where(valid, np.exp(1j * phase), 0), axis=0)),
              count, out=resultant, where=count > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        circular_sd = np.sqrt(np.maximum(-2 * np.log(np.minimum(resultant, 1.0)), 0))
    return amplitude, count, resultant, circular_sd


def sample_blocks(labels,rng):
    if (labels.ndim != 1 or not len(labels) or any(x is None for x in labels)
            or any(str(x).strip().lower() in ("", "nan", "none") for x in labels)):
        raise ValueError("block labels must be a non-empty vector without missing entries")
    unique=np.unique(labels); sampled=rng.choice(unique,len(unique),replace=True)
    return np.concatenate([np.flatnonzero(labels==x) for x in sampled]).astype(np.int64)
def main():
    p=argparse.ArgumentParser()
    for n in ("unit_input","skeleton","block_labels","block_cell_ids","output_dir"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--n_bootstrap",type=int,default=20);p.add_argument("--phase_unit",choices=("hours","radians"),default="radians")
    p.add_argument("--jitter_sigma",type=float,default=.1);p.add_argument("--candidate_top_k",type=int,default=20)
    p.add_argument("--ridge_lambda",type=float,default=0.);p.add_argument("--variance_floor",type=float,default=1e-6)
    p.add_argument("--sparsity_rate",type=float,default=.01);p.add_argument("--score_type",choices=("raw_rms","dictys_rms","stationary_rms"),default="dictys_rms");p.add_argument("--n_forward",type=int,default=3)
    p.add_argument("--max_phase_gap",type=float,default=float(np.pi/6));p.add_argument("--phase_kernel",type=float,default=10.0);p.add_argument("--epochs",type=int,required=True)
    p.add_argument("--lr",type=float,default=1e-3);p.add_argument("--batch_size",type=int,default=16);p.add_argument("--gene_chunk_size",type=int,default=16)
    p.add_argument("--seed",type=int,default=2026);p.add_argument("--device",default="cuda");p.add_argument("--checkpoint_interval",type=int,default=1);p.add_argument("--log_interval",type=int,default=1)
    p.add_argument("--fit_config", type=Path, help="Primary Module B config.json; defaults to the unit's sibling module_b/config.json")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--candidate_prior", choices=("A_kg", "A_kg_raw"))
    p.add_argument("--group_lambda", type=float)
    p.add_argument("--min_phase_gap", type=float)
    p.add_argument("--pca_components", type=int)
    p.add_argument("--pca_max_features", type=int)
    p.add_argument("--ot_anchors", type=int)
    p.add_argument("--ot_epsilon", type=float)
    p.add_argument("--ot_tolerance", type=float)
    p.add_argument("--ot_max_iter", type=int)
    p.add_argument("--ot_empty_source_policy", choices=("error", "skip_record"))
    p.set_defaults(**{name: None for name in FIT_FIELDS})
    add_progress_arguments(p)
    a=p.parse_args()
    return run_bootstrap(a)


@guarded_stage("a.output_dir", "Stage2 bootstrap")
def run_bootstrap(a):
    fit_path = a.fit_config or a.unit_input.parent / "module_b/config.json"
    fit_config = load_fit_config(fit_path, a)
    if a.n_bootstrap < 1 or a.epochs < 1:
        raise ValueError("bootstrap count and epochs must be positive")
    if not 0<a.sparsity_rate<=1:raise ValueError("--sparsity_rate must be in (0,1]")
    if a.ridge_lambda<0:raise ValueError("--ridge_lambda must be nonnegative")
    A=importlib.import_module("stage2.module_a");B=importlib.import_module("stage2.module_b")
    x=np.load(a.unit_input/"expression.npy");phase=np.load(a.unit_input/"phase.npy");genes=np.load(a.unit_input/"genes.npy",allow_pickle=True)
    kappa=np.load(a.unit_input/"phase_kappa.npy")
    if (phase.ndim != 1 or kappa.ndim != 1 or len(phase) != len(x) or len(kappa) != len(x)
            or not np.isfinite(kappa).all() or np.any(kappa < 0)):
        raise ValueError("bootstrap phase and kappa must align with observations and be valid")
    blocks=np.load(a.block_labels,allow_pickle=True)
    ids = np.load(a.unit_input / "cell_ids.npy", allow_pickle=False)
    members = np.load(a.unit_input / "pool_members.npy", allow_pickle=False)
    block_report = verify_blocks(ids, members, blocks, np.load(a.block_cell_ids, allow_pickle=False))
    if len(blocks)!=len(x):raise ValueError("block labels must align with unit observations")
    loglib=np.load(a.unit_input/"log_library_size.npy") if (a.unit_input/"log_library_size.npy").exists() else None
    batch=np.load(a.unit_input/"batch.npy",allow_pickle=True) if (a.unit_input/"batch.npy").exists() else None
    metadata_path=a.unit_input/"unit_metadata.json"
    if metadata_path.exists():
        unit_metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        ct_path,cond_path=a.unit_input/"cell_type.npy",a.unit_input/"condition.npy"
        if not (ct_path.exists() and cond_path.exists()):
            raise ValueError("unit_input must contain unit_metadata.json or cell_type.npy and condition.npy")
        cts=np.unique(np.load(ct_path,allow_pickle=True).astype(str))
        conds=np.unique(np.load(cond_path,allow_pickle=True).astype(str))
        if len(cts)!=1 or len(conds)!=1:
            raise ValueError("unit_input must contain exactly one cell_type x condition unit")
        unit_metadata={"cell_type":str(cts[0]),"condition":str(conds[0]),"n_observations":len(x)}
    if loglib is None:
        raise ValueError("bootstrap requires exact pre-jitter log-library size")
    if not np.isfinite(x).all() or not np.isfinite(phase).all():
        raise ValueError("bootstrap observations and phase must be finite")
    rng=np.random.default_rng(a.seed)
    indices=[sample_blocks(blocks,rng) for _ in range(a.n_bootstrap)]
    identity_paths = [a.skeleton, a.block_labels, a.block_cell_ids, fit_path, Path(__file__), Path(B.__file__), Path(A.__file__),
                      Path(__file__).with_name("sde_model.py")]
    identity_paths.extend(sorted(a.unit_input.glob("*.npy")))
    if metadata_path.exists():
        identity_paths.append(metadata_path)
    check_run_identity(a.output_dir, identity_paths, dict(
        fit_config=fit_config, n_bootstrap=a.n_bootstrap, epochs=a.epochs, seed=a.seed,
        sparsity_rate=a.sparsity_rate, score_type=a.score_type), a.resume)
    mark_started(a.output_dir)
    reporter=build_reporter(a,a.output_dir,device=sys.platform,step_total=4)
    reporter.start_step(1,"Stage2 bootstrap input check",message="loading one cell-type × condition unit")
    reporter.complete_step(f"bootstrap replicates={a.n_bootstrap}")
    coefs=[];selection_masks=[];edge_tf=edge_gene=None
    for b,idx in enumerate(indices):
        reporter.start_step(2,"Stage2 bootstrap resampling",total=a.n_bootstrap,
                            message=f"preparing replicate {b + 1}/{a.n_bootstrap}")
        reporter.update(b + 1,message=f"replicate {b + 1}/{a.n_bootstrap}")
        rep=a.output_dir/f"replicate_{b:03d}";inp=rep/"input";inp.mkdir(parents=True,exist_ok=True)
        np.save(inp/"expression.npy",x[idx]);np.save(inp/"phase.npy",phase[idx]);np.save(inp/"genes.npy",genes)
        np.save(inp/"phase_kappa.npy",kappa[idx])
        np.save(inp / "cell_ids.npy", ids[idx])
        lp=bp=None
        if loglib is not None:lp=inp/"log_library_size.npy";np.save(lp,loglib[idx])
        if batch is not None:bp=inp/"batch.npy";np.save(bp,batch[idx])
        (inp/"unit_metadata.json").write_text(json.dumps({**unit_metadata,"bootstrap_replicate":b,"n_observations":len(idx)},indent=2),encoding="utf-8")
        ma=rep/"module_a"; param=rep/"module_b"/"sde_parameters.npz"
        if lp is None:raise ValueError("bootstrap requires exact pre-jitter log-library size")
        A.run_module_a(inp/"expression.npy",inp/"genes.npy",ma,lp,bp,None,
                        chunk_size=a.gene_chunk_size,resume=(ma/"module_a_meta.json").exists(),
                        cell_ids_path=inp / "cell_ids.npy")
        latest=rep/"module_b"/"latest.pt"
        reporter.start_step(3,f"Stage2 bootstrap Module B | replicate {b + 1}/{a.n_bootstrap}",
                            total=a.epochs,message="refitting continuous GRN")
        B.fit(inp/"phase.npy",a.skeleton,ma,rep/"module_b",
              **fit_config,phase_kappa_path=inp/"phase_kappa.npy",epochs=a.epochs,
               seed=a.seed+b,device=a.device,resume=latest.exists(),
               checkpoint_interval=a.checkpoint_interval,
               log_interval=a.log_interval,
               progress_callback=lambda completed,total,record: reporter.update(
                   completed,total=total,
                   message=f"epoch NLL={record['global_transition_nll']:+.3e}"
               ))
        reporter.complete_step("replicate GRN refit complete")
        with np.load(param) as z:
            score_data=score_from_parameter_archive(z)
            coef=score_data["dictys_coefficients"].astype(float);coefs.append(coef)
            selection_masks.append(deterministic_top_fraction(
                score_data[a.score_type],a.sparsity_rate))
            if edge_tf is None:edge_tf=z["edge_tf_indices"];edge_gene=z["edge_gene_indices"]
            elif not(np.array_equal(edge_tf,z["edge_tf_indices"]) and np.array_equal(edge_gene,z["edge_gene_indices"])):raise ValueError("bootstrap edge axes changed")
    reporter.start_step(4,"Stage2 bootstrap summary",message="calculating edge stability statistics")
    arr=np.stack(coefs);selected=np.stack(selection_masks)
    sign=np.sign(arr[:,:,0]);pos=(sign>0).mean(0);neg=(sign<0).mean(0)
    amplitude,phase_count,resultant,circular_sd=phase_statistics(arr)
    np.savez_compressed(a.output_dir/"edge_stability.npz",edge_tf_indices=edge_tf,edge_gene_indices=edge_gene,
        selection_probability=selected.mean(0),direction_consistency=np.maximum(pos,neg),
        coefficient_mean=arr.mean(0),coefficient_sd=arr.std(0,ddof=1 if a.n_bootstrap>1 else 0),
        amplitude_mean=amplitude.mean(0),amplitude_sd=amplitude.std(0,ddof=1 if a.n_bootstrap>1 else 0),
        phase_resultant_length=resultant,phase_circular_sd_rad=circular_sd,phase_defined_replicates=phase_count)
    (a.output_dir/"stability_meta.json").write_text(json.dumps({"resampling_unit":"user-supplied block with verified disjoint source-cell membership","block_dependency_check":block_report,"complete_module_a_and_b_refit":True,
        "replicate_checkpoint_resume":True,"n_bootstrap":a.n_bootstrap,"sparsity_rate":a.sparsity_rate,
        "score_type":a.score_type,"candidate_top_k":a.candidate_top_k,"ridge_lambda":a.ridge_lambda,
        "primary_fit_config":str(fit_path),"primary_fit_config_sha256":file_hash(fit_path),
        "refit_parameters":fit_config,"phase_policy":"zero-amplitude replicates excluded; all undefined gives NaN",
        "cell_type":unit_metadata["cell_type"],"condition":unit_metadata["condition"]},indent=2),encoding="utf-8")
    reporter.complete_step("edge stability outputs written")
    reporter.complete("Stage2 bootstrap completed")
if __name__=="__main__":main()
