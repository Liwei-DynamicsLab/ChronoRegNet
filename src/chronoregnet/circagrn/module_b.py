"""Resumable periodic stochastic GRN trainer."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

from chronoregnet._execution.execution import guarded_stage, mark_started

from chronoregnet.circagrn.sde_model import (PeriodicStochasticGRN, radians as canonical_radians,
                       load_skeleton_with_prior, top_k_per_target,
                       candidate_edges as canonical_candidate_edges,
                       edge_score_components, deterministic_top_fraction,
                       group_lasso_prox, optimal_transport_pairs,
                       phase_moments, randomized_pca_embedding)




def _file_sha256(path, block_size=8 << 20):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def content_fingerprint(paths, config):
    files = [{"path": str(Path(p).resolve()), "sha256": _file_sha256(p)} for p in paths]
    payload = {"files": files, "config": config}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest(), payload


def _atomic_torch_save(value, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp); os.replace(tmp, path)


def _atomic_json(value, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path, record):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _format_epoch_record(record):
    """Compact human-readable console line; full fields remain in training_log.jsonl."""
    rho = record.get("score_spearman_previous")
    jaccard = record.get("top_fraction_jaccard_previous")
    rho_text = "-" if rho is None else f"{rho:.3f}"
    jac_text = "-" if jaccard is None else f"{jaccard:.3f}"
    return (f"[Stage2][Module B] epoch {record['epoch']:04d} | "
            f"NLL={record['global_transition_nll']:+.6e} | "
            f"objective={record['global_objective']:+.6e} | "
            f"edges>1e-4={record['edge_norm_gt_1e-4']} | "
            f"q50={record['edge_norm_q50']:.3e} q99={record['edge_norm_q99']:.3e} | "
            f"rank_rho={rho_text} top1%_J={jac_text} | "
            f"epoch={record['epoch_seconds']:.1f}s total={record['cumulative_elapsed_seconds']/60:.1f}min")


def _format_checkpoint(epoch, target_epochs, checkpoint, cumulative_seconds):
    return (f"[Stage2][Checkpoint] saved latest.pt | epoch {epoch}/{target_epochs} | "
            f"elapsed={cumulative_seconds/60:.1f}min | path={Path(checkpoint).resolve()}")

def _coerce_rng_state(value):
    """Convert legacy NumPy/list RNG states to the ByteTensor expected by PyTorch."""
    if isinstance(value, torch.Tensor):
        state = value.detach().cpu()
    else:
        state = torch.as_tensor(value)
    if state.dtype != torch.uint8:
        state = state.to(dtype=torch.uint8)
    return state.contiguous()


def _restore_rng_states(saved, device):
    np.random.set_state(saved["numpy_rng_state"])
    torch.set_rng_state(_coerce_rng_state(saved["torch_rng_state"]))
    if device.type == "cuda" and saved.get("cuda_rng_state_all") is not None:
        states = saved["cuda_rng_state_all"]
        if isinstance(states, torch.Tensor) and states.ndim == 2:
            states = list(states)
        states = [_coerce_rng_state(state) for state in states]
        torch.cuda.set_rng_state_all(states)

def _gaussian_terms(observed, predicted, dt, q, jitter_sigma, variance_floor):
    variance = (q[None, :] * dt[:, None] + 2 * jitter_sigma**2 + variance_floor).clamp_min(variance_floor)
    return 0.5 * (observed - predicted).square() / variance + 0.5 * torch.log(variance)


def _group_penalty(model, group_lambda):
    return group_lambda * model.group_norm().mean()



@torch.no_grad()
def _global_nll(model, x, tf_expression_state, phase_features, source, destination, dt, pair_weight,
                jitter_sigma, variance_floor, batch_size, device):
    numerator = 0.0
    denominator = float(pair_weight.sum())
    for start in range(0, len(source), batch_size):
        ids = slice(start, min(start + batch_size, len(source)))
        si, di = source[ids], destination[ids]
        xs = torch.from_numpy(x[si]).to(device)
        observed = torch.from_numpy(x[di] - x[si]).to(device)
        tf = torch.from_numpy(tf_expression_state[si]).to(device)
        ph = torch.from_numpy(phase_features[si]).to(device)
        dtt = torch.from_numpy(dt[ids]).to(device)
        weights = torch.from_numpy(pair_weight[ids]).to(device)
        terms = _gaussian_terms(observed, model(xs, tf, ph, dtt), dtt, model.q,
                                jitter_sigma, variance_floor).mean(1)
        numerator += float((weights * terms).sum().cpu())
    return numerator / max(denominator, 1e-12)


def _epoch_record(model, epoch, training_estimate, global_nll, penalty, epoch_s,
                  cumulative_s, device):
    norm = model.group_norm().detach().cpu().numpy()
    q = model.q.detach().cpu().numpy(); delta = model.delta.detach().cpu().numpy()
    rec = {
        "event": "epoch", "epoch": int(epoch),
        "minibatch_nll_estimate": float(training_estimate),
        "global_transition_nll": float(global_nll),
        "regularization_penalty": float(penalty),
        "global_objective": float(global_nll + penalty),
        "epoch_seconds": float(epoch_s), "cumulative_elapsed_seconds": float(cumulative_s),
        "n_candidate_edges": int(norm.size),
        "edge_norm_gt_0": int((norm > 0).sum()), "edge_norm_gt_1e-6": int((norm > 1e-6).sum()),
        "edge_norm_gt_1e-4": int((norm > 1e-4).sum()), "edge_norm_gt_1e-3": int((norm > 1e-3).sum()),
        "edge_norm_q50": float(np.quantile(norm, .5)), "edge_norm_q90": float(np.quantile(norm, .9)),
        "edge_norm_q99": float(np.quantile(norm, .99)), "edge_norm_max": float(norm.max()),
        "diffusion_q_min": float(q.min()), "diffusion_q_median": float(np.median(q)), "diffusion_q_max": float(q.max()),
        "degradation_min": float(delta.min()), "degradation_median": float(np.median(delta)), "degradation_max": float(delta.max()),
    }
    if device.type == "cuda":
        rec.update(cuda_allocated_mb=float(torch.cuda.memory_allocated(device) / 2**20),
                   cuda_reserved_mb=float(torch.cuda.memory_reserved(device) / 2**20))
    return rec



def _ranking_diagnostics(model, previous_score, previous_nll, current_nll, fraction=.01):
    b0 = model.beta0.detach().cpu().numpy()
    bc = model.cos_h1.detach().cpu().numpy()
    bs = model.sin_h1.detach().cpu().numpy()
    score = np.sqrt(b0 * b0 + .5 * (bc * bc + bs * bs)).astype(np.float32)
    result = {"relative_nll_change": None, "score_spearman_previous": None,
              "top_fraction": fraction, "top_fraction_jaccard_previous": None}
    if previous_nll is not None:
        result["relative_nll_change"] = float(abs(current_nll - previous_nll) / max(1., abs(previous_nll)))
    if previous_score is not None and len(score) > 1:
        current_rank = rankdata(score, method="average")
        previous_rank = rankdata(previous_score, method="average")
        if np.ptp(current_rank) > 0 and np.ptp(previous_rank) > 0:
            result["score_spearman_previous"] = float(np.corrcoef(current_rank, previous_rank)[0, 1])
        a = deterministic_top_fraction(score, fraction)
        b = deterministic_top_fraction(previous_score, fraction)
        result["top_fraction_jaccard_previous"] = float((a & b).sum() / max((a | b).sum(), 1))
    return result, score

@guarded_stage("out_dir", "Stage2 Module B")
def fit(phase_path, skeleton_npz, module_a_dir, out_dir, *, phase_unit="radians",
        phase_kappa_path=None, jitter_sigma=.1, candidate_prior="A_kg_raw",
        candidate_top_k=20, ridge_lambda=0., group_lambda=10., n_forward=3,
        min_phase_gap=np.pi / 12, max_phase_gap=np.pi / 6,
        phase_kernel=10., pca_components=16, pca_max_features=512,
        ot_anchors=24, ot_epsilon=.1, ot_tolerance=1e-6, ot_max_iter=1000,
        ot_empty_source_policy="error",
        epochs=500, lr=1e-3, batch_size=64, gene_chunk_size=64, seed=2026,
        device="auto", resume=False, checkpoint_interval=1, log_interval=1,
        variance_floor=1e-6, progress_callback=None, console_detail="progress",
        phase_representation="latent", source_mask_path=None):
    """Fit full-data OT-SDE to the requested epoch; no validation split is used."""
    if min(epochs, checkpoint_interval, log_interval, batch_size) < 1:
        raise ValueError("epochs, intervals, and batch_size must be positive")
    if console_detail not in ("progress", "verbose"):
        raise ValueError("console_detail must be 'progress' or 'verbose'")
    if phase_kappa_path is None:
        raise ValueError("phase_kappa_path is required for uncertainty-aware Stage2")
    if min(jitter_sigma, ridge_lambda, group_lambda, variance_floor) < 0:
        raise ValueError("noise, penalties and variance parameters must be non-negative")
    if ridge_lambda != 0:
        raise ValueError("ridge is excluded from the primary group-lasso model")
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                       else ("cpu" if device == "auto" else device))
    module_a_dir = Path(module_a_dir)
    expression_path = module_a_dir / "technical_corrected_expression.npy"
    genes_path = module_a_dir / "gene_names.npy"
    x = np.load(expression_path).astype(np.float32)
    genes_a = np.load(genes_path, allow_pickle=True).astype(str)
    phase = canonical_radians(np.load(phase_path), phase_unit)
    kappa = np.load(phase_kappa_path).astype(np.float32).reshape(-1)
    expected_phase = phase_moments(phase, kappa, representation=phase_representation)
    source_mask = None if source_mask_path is None else np.load(source_mask_path, allow_pickle=False)
    tf_names, genes, full_mask, prior = load_skeleton_with_prior(
        skeleton_npz, candidate_prior)
    _, _, full_self_edges = canonical_candidate_edges(full_mask, tf_names, genes)
    mask = top_k_per_target(full_mask, prior, candidate_top_k,
                            tf_names=tf_names, gene_names=genes)
    if (not np.array_equal(genes, genes_a) or len(x) != len(phase)
            or len(kappa) != len(phase)):
        raise ValueError("Expression, phase, kappa, and skeleton axes do not match")
    gene_index = {g: i for i, g in enumerate(genes)}
    missing = [tf for tf in tf_names if tf not in gene_index]
    if missing:
        raise ValueError(f"{len(missing)} skeleton TFs are absent from expression")
    tf_gene = np.asarray([gene_index[tf] for tf in tf_names])
    tf_raw = x[:, tf_gene]
    tf_center = tf_raw.mean(0)
    tf_scale = np.maximum(tf_raw.std(0), 1e-6)
    tf_expression_state = ((tf_raw - tf_center) / tf_scale).astype(np.float32)
    edge_tf, edge_gene, _ = canonical_candidate_edges(mask, tf_names, genes)
    transport_embedding, pca_meta = randomized_pca_embedding(
        x, n_components=pca_components, max_features=pca_max_features, seed=seed)
    source, destination, dt, pair_weight, transport_diagnostics = optimal_transport_pairs(
        phase, transport_embedding, n_forward=n_forward,
        min_gap=min_phase_gap, max_gap=max_phase_gap, n_anchors=ot_anchors,
        epsilon=ot_epsilon, tolerance=ot_tolerance, max_iter=ot_max_iter,
        empty_source_policy=ot_empty_source_policy, source_mask=source_mask)
    q0 = np.maximum(
        np.var(x[destination] - x[source], axis=0) / max(float(dt.mean()), 1e-4),
        1e-4).astype(np.float32)
    model = PeriodicStochasticGRN(
        len(genes), edge_tf, edge_gene, q0, gene_chunk_size=gene_chunk_size).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "latest.pt"
    best_train_checkpoint = out / "best_train_nll.pt"
    log_path = out / "training_log.jsonl"
    checkpoint_log_path = out / "checkpoint_log.jsonl"
    config = dict(
        phase_unit=phase_unit, jitter_sigma=jitter_sigma,
        candidate_prior=candidate_prior, candidate_top_k=candidate_top_k,
        ridge_lambda=ridge_lambda, group_lambda=group_lambda, n_forward=n_forward,
        min_phase_gap=min_phase_gap, max_phase_gap=max_phase_gap,
        phase_kernel=phase_kernel, pca_components=pca_components,
        pca_max_features=pca_max_features, ot_anchors=ot_anchors,
        ot_epsilon=ot_epsilon, ot_tolerance=ot_tolerance,
        ot_max_iter=ot_max_iter,
        ot_empty_source_policy=ot_empty_source_policy,
        lr=lr, batch_size=batch_size,
        gene_chunk_size=gene_chunk_size, seed=seed, variance_floor=variance_floor)
    identity_paths = [phase_path, phase_kappa_path, skeleton_npz, expression_path, genes_path,
                      Path(__file__), Path(__file__).with_name("sde_model.py")]
    if phase_representation != "latent" or source_mask_path is not None:
        config.update(phase_representation=phase_representation,
                      concentration_attenuation_used=phase_representation == "latent",
                      common_source_mask_used=source_mask_path is not None)
    if source_mask_path is not None:
        identity_paths.append(source_mask_path)
    expression_ids = module_a_dir / "cell_ids.npy"
    phase_ids = Path(phase_path).parent / "cell_ids.npy"
    if expression_ids.exists() != phase_ids.exists():
        raise ValueError("phase and expression must both retain the cell ID axis")
    if expression_ids.exists():
        if not np.array_equal(np.load(expression_ids), np.load(phase_ids)):
            raise ValueError("phase and expression cell IDs differ")
        identity_paths.extend([expression_ids, phase_ids])
    fingerprint, fingerprint_payload = content_fingerprint(identity_paths, config)
    history, start_epoch, previous_elapsed = [], 1, 0.0
    previous_score = previous_nll = None
    best_train_nll, best_train_epoch = np.inf, None
    if resume:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Resume requested but checkpoint absent: {checkpoint}")
        from chronoregnet.circagrn.recover_interruption import is_interrupted, require_review
        interrupted = is_interrupted(out)
        if interrupted:
            require_review(out)
        saved = torch.load(checkpoint, map_location=dev, weights_only=False)
        if saved.get("fingerprint") != fingerprint:
            raise ValueError("Checkpoint fingerprint differs from current inputs or configuration")
        if epochs < int(saved["epoch"]):
            raise ValueError("requested epochs precede the saved checkpoint")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        history = saved["history"]
        start_epoch = int(saved["epoch"]) + 1
        previous_elapsed = float(saved.get("cumulative_elapsed_seconds", 0.0))
        previous_score = saved.get("previous_score")
        previous_nll = history[-1]["global_transition_nll"] if history else None
        best_train_nll = float(saved.get("best_train_nll", np.inf))
        best_train_epoch = saved.get("best_train_epoch")
        _restore_rng_states(saved, dev)
    elif any(out.iterdir()):
        raise FileExistsError(
            f"Module B output is not empty: {out}; use a verified resume or a new directory")
    mark_started(out)
    if resume and interrupted:
        # Retain the crashed log in the recovery bundle; resume at the durable checkpoint.
        temporary = log_path.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(row) + "\n" for row in history), encoding="utf-8")
        os.replace(temporary, log_path)
    _atomic_json({"status": "RUNNING", "start_epoch": start_epoch, "target_epochs": epochs},
                 out / "execution_state.json")
    _atomic_json({
        **config, "target_total_epochs": epochs, "device_requested": device,
        "checkpoint_interval": checkpoint_interval, "log_interval": log_interval,
        "console_detail": console_detail,
        "tf_input": "standardized_corrected_TF_expression_proxy_not_biochemical_activity",
        "training_partition": "all_profiles_no_validation_split",
        "checkpoint_selection": f"epoch_{epochs}_requested_endpoint; best_train_nll_diagnostic_only",
        "pca": pca_meta,
    }, out / "config.json")
    _atomic_json({
        "method": "masked_entropic_OT_then_top_k_per_source",
        "population_interpretation": "pseudo_transition_not_observed_lineage",
        "empty_source_policy": ot_empty_source_policy,
        "diagnostics": transport_diagnostics,
    }, out / "transport_meta.json")
    start = {
        "event": "resume" if resume else "start", "start_epoch": start_epoch,
        "target_epochs": epochs, "device": str(dev), "n_cells": len(x),
        "n_genes": len(genes), "candidate_prior": candidate_prior,
        "candidate_top_k": candidate_top_k, "min_phase_gap": min_phase_gap,
        "max_phase_gap": max_phase_gap, "n_edges_before_top_k": int(full_mask.nnz),
        "n_self_edges_raw": int(full_self_edges), "n_edges": len(edge_tf),
        "n_transitions": len(source), "fingerprint": fingerprint,
    }
    _append_jsonl(checkpoint_log_path, start)
    mode = "resume" if resume else "start"
    if console_detail == "verbose" or progress_callback is None:
        print(f"[Stage2][Module B] {mode} | epoch {start_epoch-1}/{epochs} | "
              f"cells={len(x)} genes={len(genes)} edges={len(edge_tf)} "
              f"OT_transitions={len(source)} | prior={candidate_prior} "
              f"top_k={candidate_top_k} | device={dev}", flush=True)
    session_started = time.time()
    total_pair_weight = float(pair_weight.sum())
    n_pairs = len(source)
    for epoch in range(start_epoch, epochs + 1):
        epoch_started = time.time()
        minibatch_estimates = []
        for _ in range(0, n_pairs, batch_size):
            ids = np.random.randint(0, n_pairs, size=min(batch_size, n_pairs))
            si, di = source[ids], destination[ids]
            xs = torch.from_numpy(x[si]).to(dev)
            observed = torch.from_numpy(x[di] - x[si]).to(dev)
            tf = torch.from_numpy(tf_expression_state[si]).to(dev)
            ph = torch.from_numpy(expected_phase[si]).to(dev)
            dtt = torch.from_numpy(dt[ids]).to(dev)
            weights = torch.from_numpy(pair_weight[ids]).to(dev)
            optimizer.zero_grad(set_to_none=True)
            terms = _gaussian_terms(
                observed, model(xs, tf, ph, dtt), dtt, model.q,
                jitter_sigma, variance_floor).mean(1)
            nll_estimate = n_pairs * (weights * terms).mean() / total_pair_weight
            nll_estimate.backward()
            optimizer.step()
            group_lasso_prox(model, lr, group_lambda)
            minibatch_estimates.append(float(nll_estimate.detach().cpu()))
        global_nll = _global_nll(
            model, x, tf_expression_state, expected_phase, source, destination,
            dt, pair_weight, jitter_sigma, variance_floor, batch_size, dev)
        penalty_value = float(_group_penalty(model, group_lambda).detach().cpu())
        cumulative = previous_elapsed + time.time() - session_started
        record = _epoch_record(
            model, epoch, np.mean(minibatch_estimates), global_nll,
            penalty_value, time.time() - epoch_started, cumulative, dev)
        record["regularizer"] = "candidate_count_normalized_edge_group_lasso"
        record["group_lambda"] = float(group_lambda)
        if not np.isfinite(record["global_objective"]):
            raise FloatingPointError(f"Non-finite objective at epoch {epoch}")
        diagnostics, previous_score = _ranking_diagnostics(
            model, previous_score, previous_nll, global_nll)
        record.update(diagnostics)
        previous_nll = global_nll
        history.append(record)
        if epoch % log_interval == 0 or epoch == epochs:
            _append_jsonl(log_path, record)
            if console_detail == "verbose":
                print(_format_epoch_record(record), flush=True)
        if progress_callback is not None:
            progress_callback(epoch, epochs, record)
        is_best = global_nll < best_train_nll
        if is_best:
            best_train_nll = float(global_nll)
            best_train_epoch = int(epoch)
        payload = {
            "version": 3, "epoch": epoch, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "history": history,
            "cumulative_elapsed_seconds": cumulative,
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None,
            "fingerprint": fingerprint, "fingerprint_payload": fingerprint_payload,
            "previous_score": previous_score, "best_train_nll": best_train_nll,
            "best_train_epoch": best_train_epoch,
        }
        if epoch % checkpoint_interval == 0 or epoch == epochs:
            _atomic_torch_save(payload, checkpoint)
            checkpoint_event = {
                "event": "checkpoint_saved", "epoch": int(epoch),
                "target_epochs": int(epochs), "path": str(checkpoint.resolve()),
                "cumulative_elapsed_seconds": float(cumulative),
                "global_transition_nll": float(global_nll),
            }
            _append_jsonl(checkpoint_log_path, checkpoint_event)
            if console_detail == "verbose":
                print(_format_checkpoint(epoch, epochs, checkpoint, cumulative), flush=True)
        if is_best:
            _atomic_torch_save(payload, best_train_checkpoint)
    b0 = model.beta0.detach().cpu().numpy()
    bc = model.cos_h1.detach().cpu().numpy()
    bs = model.sin_h1.detach().cpu().numpy()
    q = model.q.detach().cpu().numpy()
    degradation = model.delta.detach().cpu().numpy()
    scores = edge_score_components(
        b0, bc, bs, edge_tf, edge_gene, q, tf_scale, tf_gene, degradation)
    bounds = []
    for theta in np.linspace(0., 2 * np.pi, 100, endpoint=False):
        weight = b0 + bc * np.cos(theta) + bs * np.sin(theta)
        row_sum = np.bincount(edge_gene, weights=np.abs(weight) / tf_scale[edge_tf], minlength=len(genes))
        bounds.append(float(np.max(row_sum - degradation)))
    uniform_bound = float(np.max(np.bincount(
        edge_gene, weights=(np.abs(b0) + np.hypot(bc, bs)) / tf_scale[edge_tf],
        minlength=len(genes)) - degradation))
    arrays = dict(
        tf_names=tf_names, gene_names=genes,
        edge_tf_indices=edge_tf, edge_gene_indices=edge_gene, beta_e0=b0,
        fourier_cos=bc, fourier_sin=bs,
        basal_drift=model.basal.detach().cpu().numpy(), degradation=degradation,
        diffusion_variance=q, tf_center=tf_center, tf_scale=tf_scale,
        tf_gene_indices=tf_gene, raw_rms=scores["raw_rms"],
        dictys_factor=scores["dictys_factor"], dictys_rms=scores["dictys_rms"],
        stationary_factor=scores["stationary_factor"],
        stationary_rms=scores["stationary_rms"])
    np.savez_compressed(out / "sde_parameters.npz", **arrays)
    _atomic_json(history, out / "history.json")
    _atomic_json({
        "model": "cell_type_specific_continuous_periodic_stochastic_grn",
        "objective": "OT_weighted_gaussian_transition_nll_plus_edge_group_lasso",
        "phase_representation": phase_representation,
        "common_source_mask_used": source_mask_path is not None,
        "completed_epochs": int(history[-1]["epoch"]) if history else start_epoch - 1,
        "n_transitions": n_pairs, "n_edges_before_top_k": int(full_mask.nnz),
        "n_edges": len(edge_tf), "excluded_self_edges": int(full_self_edges),
        "jitter_sigma": jitter_sigma, "variance_jitter_term": 2 * jitter_sigma**2,
        "candidate_prior": candidate_prior, "candidate_top_k": candidate_top_k,
        "ridge_lambda": ridge_lambda, "group_lambda": group_lambda,
        "random_cell_split": False,
        "training_partition": "all_profiles_no_validation_split",
        "checkpoint_policy": f"epoch_{epochs}_requested_endpoint; best_train_nll_is_diagnostic_not_validation",
        "ATAC_role": "static_candidate_support_and_pretraining_ranking_only",
        "tf_input": "standardized_corrected_TF_expression_proxy_not_biochemical_activity",
        "best_training_transition_nll": best_train_nll,
        "best_training_nll_epoch": best_train_epoch,
        "edge_score_primary": "dictys_rms",
        "gershgorin_max_upper_bound": max(bounds),
        "gershgorin_phase_grid_size": 100,
        "gershgorin_interpretation": "scale-corrected sampled Jacobian bound; finite sampling does not certify all phases",
        "uniform_jacobian_row_bound": uniform_bound,
        "uniform_bound_interpretation": "negative implies a uniformly negative infinity-norm matrix measure for fixed coefficients and exogenous phase; nonnegative is inconclusive",
        "fingerprint": fingerprint,
        "log_files": {
            "training": "training_log.jsonl", "checkpoints": "checkpoint_log.jsonl",
            "latest": "latest.pt", "best_training_diagnostic": "best_train_nll.pt",
            "transport": "transport_meta.json",
        },
    }, out / "model_meta.json")
    if history and (console_detail == "verbose" or progress_callback is None):
        final = history[-1]
        print(f"[Stage2][Module B] completed | epochs={final['epoch']} | "
              f"final_NLL={final['global_transition_nll']:+.6e} | "
              f"output={out.resolve()}", flush=True)
    _atomic_json({"status": "COMPLETE", "completed_epochs": epochs}, out / "execution_state.json")
    return out
