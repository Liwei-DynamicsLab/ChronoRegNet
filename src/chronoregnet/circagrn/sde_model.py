"""Canonical sparse continuous-periodic stochastic GRN model utilities.

Library module imported by module_b.py; no standalone CLI.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import i0e, i1e
import torch
from torch import nn
import torch.nn.functional as F


def radians(phase, unit="radians"):
    p = np.asarray(phase, dtype=np.float32).reshape(-1)
    if unit not in {"radians", "hours"}:
        raise ValueError("phase unit must be radians or hours")
    return np.mod(p * (2 * np.pi / 24) if unit == "hours" else p, 2 * np.pi).astype(np.float32)


def forward_pairs(phase, n_forward=3, min_gap=np.pi / 12,
                  max_gap=np.pi / 6, lambda_phase=10.0):
    """Deterministic forward neighbors without arbitrary same-phase transitions.

    Candidates are ranked by positive circular gap and then original row index. Thus
    duplicated phases are excluded, and unstable ordering of tied phase values cannot
    change the graph.
    """
    phase = np.asarray(phase, dtype=np.float64).reshape(-1)
    if (n_forward < 1 or not (0 <= min_gap < max_gap <= 2 * np.pi)
            or lambda_phase < 0):
        raise ValueError("invalid forward-pair parameters")
    source, destination, delta, weight = [], [], [], []
    indices = np.arange(len(phase))
    for i in range(len(phase)):
        gap = np.mod(phase - phase[i], 2 * np.pi)
        valid = indices[(gap >= max(min_gap, 1e-7)) & (gap <= max_gap)]
        if not len(valid):
            continue
        order = np.lexsort((valid, gap[valid]))
        chosen = valid[order[:n_forward]]
        d = gap[chosen]
        w = np.exp(-lambda_phase * d * d)
        w /= w.sum()
        source.extend([i] * len(chosen)); destination.extend(chosen)
        delta.extend(d); weight.extend(w)
    if not source:
        raise ValueError("no phase-local forward transitions")
    return (np.asarray(source, np.int64), np.asarray(destination, np.int64),
            np.asarray(delta, np.float32), np.asarray(weight, np.float32))


def phase_moments(phase, kappa, representation="latent"):
    """Use posterior moments by default, or unit vectors in the point-phase experiment."""
    theta = np.asarray(phase, dtype=np.float64).reshape(-1)
    concentration = np.asarray(kappa, dtype=np.float64).reshape(-1)
    if len(theta) != len(concentration):
        raise ValueError("phase and kappa axes do not match")
    if (not np.isfinite(theta).all() or not np.isfinite(concentration).all()
            or np.any(concentration < 0)):
        raise ValueError("phase/kappa must be finite and kappa non-negative")
    if representation == "point":
        return np.column_stack((np.cos(theta), np.sin(theta))).astype(np.float32)
    if representation != "latent":
        raise ValueError("phase representation must be latent or point")
    rho = i1e(concentration) / np.maximum(
        i0e(concentration), np.finfo(np.float64).tiny)
    return np.column_stack((rho * np.cos(theta), rho * np.sin(theta))).astype(
        np.float32
    )


def randomized_pca_embedding(expression, n_components=16, max_features=512,
                             seed=2026):
    """Deterministic label-free PCA embedding for the OT expression cost."""
    x = np.asarray(expression, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expression must be a finite two-dimensional array")
    n_components = min(int(n_components), x.shape[0] - 1, x.shape[1])
    if n_components < 1:
        raise ValueError("PCA requires at least two observations")
    variance = x.var(axis=0, dtype=np.float64)
    feature_order = np.lexsort((np.arange(x.shape[1]), -variance))
    feature_index = feature_order[:min(int(max_features), x.shape[1])]
    selected = x[:, feature_index].astype(np.float64, copy=True)
    selected -= selected.mean(axis=0)
    scale = selected.std(axis=0)
    valid = scale > 1e-8
    selected = selected[:, valid]
    scale = scale[valid]
    if selected.shape[1] < n_components:
        n_components = selected.shape[1]
    if n_components < 1:
        raise ValueError("PCA has no non-constant expression features")
    selected /= scale
    rank = min(selected.shape[1], n_components + 8)
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((selected.shape[1], rank))
    sample_basis = selected @ projection
    sample_basis = selected @ (selected.T @ sample_basis)
    q, _ = np.linalg.qr(sample_basis, mode="reduced")
    small = q.T @ selected
    left, singular, _ = np.linalg.svd(small, full_matrices=False)
    embedding = (q @ left[:, :n_components]) * singular[:n_components]
    return embedding.astype(np.float32), {
        "n_components": int(n_components),
        "n_features_considered": int(len(feature_index)),
        "n_nonconstant_features": int(selected.shape[1]),
        "seed": int(seed),
    }


def _sinkhorn_masked(cost, allowed, epsilon, tolerance, max_iter):
    rows = np.flatnonzero(allowed.any(axis=1))
    cols = np.flatnonzero(allowed[rows].any(axis=0))
    if not len(rows) or not len(cols):
        raise ValueError("OT anchor has no eligible phase support")
    support = allowed[np.ix_(rows, cols)]
    if not support.any(axis=1).all() or not support.any(axis=0).all():
        raise ValueError("OT phase mask contains unsupported marginals")
    local_cost = cost[np.ix_(rows, cols)]
    finite = local_cost[support]
    shifted = local_cost - finite.min()
    kernel = np.where(support, np.exp(-shifted / epsilon), 0.0)
    kernel[support] = np.maximum(kernel[support], np.finfo(np.float64).tiny)
    a = np.full(len(rows), 1.0 / len(rows), dtype=np.float64)
    feasible_reference = support / support.sum(axis=1, keepdims=True)
    feasible_reference *= a[:, None]
    b = feasible_reference.sum(axis=0)
    u = np.ones_like(a)
    v = np.ones_like(b)
    error = np.inf
    for iteration in range(1, int(max_iter) + 1):
        u = a / np.maximum(kernel @ v, np.finfo(np.float64).tiny)
        v = b / np.maximum(kernel.T @ u, np.finfo(np.float64).tiny)
        if iteration % 10 == 0 or iteration == max_iter:
            plan = (u[:, None] * kernel) * v[None, :]
            error = max(np.max(np.abs(plan.sum(1) - a)),
                        np.max(np.abs(plan.sum(0) - b)))
            if error <= tolerance:
                break
    if not np.isfinite(error) or error > tolerance:
        raise RuntimeError(
            f"Sinkhorn did not converge: error={error:.3e}, iterations={iteration}"
        )
    return rows, cols, plan, float(error), int(iteration)


def optimal_transport_pairs(phase, embedding, n_forward=3,
                            min_gap=np.pi / 12, max_gap=np.pi / 6,
                            n_anchors=24, epsilon=0.1, tolerance=1e-6,
                            max_iter=1000, empty_source_policy="error", source_mask=None):
    """Build sparse expression/phase OT pseudo-transitions on one full unit."""
    theta = np.asarray(phase, dtype=np.float64).reshape(-1)
    state = np.asarray(embedding, dtype=np.float64)
    if state.ndim != 2 or len(state) != len(theta):
        raise ValueError("phase and OT embedding axes do not match")
    if empty_source_policy not in {"error", "skip_record"}:
        raise ValueError("empty_source_policy must be error or skip_record")
    if (n_forward < 1 or n_anchors < 4 or epsilon <= 0 or tolerance <= 0
            or max_iter < 1 or not (0 < min_gap < max_gap < 2 * np.pi)):
        raise ValueError("invalid OT configuration")
    anchor_index = np.floor(np.mod(theta, 2 * np.pi) * n_anchors / (2 * np.pi)).astype(int)
    all_index = np.arange(len(theta))
    # In a matched comparison only origins are restricted. All destinations stay eligible.
    source_allowed = np.ones(len(theta), dtype=bool) if source_mask is None else np.asarray(source_mask)
    if (source_allowed.dtype != np.bool_ or source_allowed.shape != theta.shape
            or not source_allowed.any()):
        raise ValueError("source_mask must select at least one source on the boolean profile axis")
    sources_out, destinations_out, gaps_out, weights_out = [], [], [], []
    diagnostics = []
    for anchor in range(n_anchors):
        source_index = all_index[(anchor_index == anchor) & source_allowed]
        if not len(source_index):
            if empty_source_policy == "error":
                raise ValueError(f"OT anchor {anchor} has no source profiles")
            diagnostics.append({
                "anchor": int(anchor),
                "status": "skipped_empty_source",
                "n_source": 0,
                "n_destination": 0,
                "eligible_fraction": None,
                "expression_cost_median": None,
                "phase_cost_median": None,
                "sinkhorn_marginal_error": None,
                "sinkhorn_iterations": 0,
            })
            continue
        gap = np.mod(theta[None, :] - theta[source_index, None], 2 * np.pi)
        allowed = (gap >= min_gap) & (gap <= max_gap)
        n_source_total = int(len(source_index))
        supported_source = allowed.any(axis=1)
        n_source_skipped = int((~supported_source).sum())
        if n_source_skipped:
            if empty_source_policy == "error":
                raise ValueError(f"OT anchor {anchor} has source profiles without destinations")
            source_index = source_index[supported_source]
            gap = gap[supported_source]
            allowed = allowed[supported_source]
            if not len(source_index):
                diagnostics.append({
                    "anchor": int(anchor),
                    "status": "skipped_no_supported_source",
                    "n_source_total": n_source_total,
                    "n_source": 0,
                    "n_source_skipped_no_destination": n_source_skipped,
                    "n_destination": 0,
                    "eligible_fraction": None,
                    "expression_cost_median": None,
                    "phase_cost_median": None,
                    "sinkhorn_marginal_error": None,
                    "sinkhorn_iterations": 0,
                })
                continue
        destination_index = all_index[allowed.any(axis=0)]
        allowed = allowed[:, destination_index]
        source_state = state[source_index]
        destination_state = state[destination_index]
        expression_cost = (
            np.sum(source_state * source_state, axis=1)[:, None]
            + np.sum(destination_state * destination_state, axis=1)[None, :]
            - 2.0 * source_state @ destination_state.T
        )
        expression_cost = np.maximum(expression_cost, 0.0)
        phase_cost = gap[:, destination_index] ** 2
        expression_scale = float(np.median(expression_cost[allowed]))
        phase_scale = float(np.median(phase_cost[allowed]))
        expression_scale = max(expression_scale, np.finfo(np.float64).eps)
        phase_scale = max(phase_scale, np.finfo(np.float64).eps)
        cost = expression_cost / expression_scale + phase_cost / phase_scale
        local_rows, local_cols, plan, error, iterations = _sinkhorn_masked(
            cost, allowed, epsilon, tolerance, max_iter
        )
        for row_position, row in enumerate(local_rows):
            eligible = np.flatnonzero(plan[row_position] > 0)
            order = np.lexsort((local_cols[eligible], -plan[row_position, eligible]))
            chosen = eligible[order[:n_forward]]
            mass = plan[row_position, chosen]
            mass /= mass.sum()
            source_global = source_index[row]
            destination_global = destination_index[local_cols[chosen]]
            sources_out.extend([source_global] * len(chosen))
            destinations_out.extend(destination_global.tolist())
            gaps_out.extend(np.mod(theta[destination_global] - theta[source_global],
                                   2 * np.pi).tolist())
            weights_out.extend(mass.tolist())
        diagnostics.append({
            "anchor": int(anchor),
            "status": "processed_with_skipped_sources" if n_source_skipped else "processed",
            "n_source_total": n_source_total,
            "n_source": int(len(source_index)),
            "n_source_skipped_no_destination": n_source_skipped,
            "n_destination": int(len(destination_index)),
            "eligible_fraction": float(allowed.mean()),
            "expression_cost_median": expression_scale,
            "phase_cost_median": phase_scale,
            "sinkhorn_marginal_error": error,
            "sinkhorn_iterations": iterations,
        })
    source = np.asarray(sources_out, dtype=np.int64)
    destination = np.asarray(destinations_out, dtype=np.int64)
    delta = np.asarray(gaps_out, dtype=np.float32)
    weight = np.asarray(weights_out, dtype=np.float32)
    if (np.any(delta < min_gap - 1e-7) or np.any(delta > max_gap + 1e-7)
            or not np.isfinite(weight).all()):
        raise RuntimeError("OT pruning violated its phase or weight contract")
    if not len(source):
        raise RuntimeError("OT support rules produced no source-destination pairs")
    per_source = np.bincount(source, weights=weight, minlength=len(theta))
    used_source = np.unique(source)
    if not np.allclose(per_source[used_source], 1.0, atol=1e-5):
        raise RuntimeError("Sparse OT weights do not sum to one per retained source")
    if empty_source_policy == "error" and not np.array_equal(used_source, np.flatnonzero(source_allowed)):
        raise RuntimeError("Strict OT policy unexpectedly omitted source profiles")
    return source, destination, delta, weight, diagnostics


@torch.no_grad()
def group_lasso_prox(model, learning_rate, group_lambda):
    """Proximal step for the candidate-count-normalized edge group penalty."""
    if learning_rate < 0 or group_lambda < 0:
        raise ValueError("learning_rate and group_lambda must be non-negative")
    norm = model.group_norm()
    threshold = learning_rate * group_lambda / max(model.n_edges, 1)
    factor = torch.clamp(1.0 - threshold / norm.clamp_min(1e-20), min=0.0)
    model.beta0.mul_(factor)
    model.cos_h1.mul_(factor)
    model.sin_h1.mul_(factor)
    return int((factor == 0).sum().item())


def _csr_from_npz(z, prefix):
    return sp.csr_matrix((z[f"{prefix}_data"], z[f"{prefix}_indices"],
                          z[f"{prefix}_indptr"]),
                         shape=tuple(z[f"{prefix}_shape"].astype(int)))


def load_skeleton(path):
    z = np.load(path, allow_pickle=True)
    matrix = _csr_from_npz(z, "tfgb")
    return z["tf_names"].astype(str), z["gene_names"].astype(str), matrix


def load_skeleton_with_prior(path, prior_key="A_kg"):
    """Load the binary mask and a selected deterministic edge prior."""
    z = np.load(path, allow_pickle=True)
    mask = _csr_from_npz(z, "tfgb")
    required = {f"{prior_key}_{suffix}" for suffix in ("data", "indices", "indptr", "shape")}
    missing = sorted(required - set(z.files))
    if missing:
        raise ValueError(f"skeleton lacks {prior_key} prior arrays: {missing}")
    prior = _csr_from_npz(z, prior_key)
    if mask.shape != prior.shape or not np.array_equal(mask.indptr, prior.indptr) or not np.array_equal(mask.indices, prior.indices):
        raise ValueError(f"{prior_key} and tfgb candidate supports differ")
    return z["tf_names"].astype(str), z["gene_names"].astype(str), mask, prior

def top_k_per_target(mask, prior, top_k=20, *, tf_names=None, gene_names=None):
    """Keep strongest prior-supported regulators per target with deterministic ties.

    Self-regulatory candidates are removed *before* ranking so a self-edge
    cannot consume one of the requested ``top_k`` slots.
    """
    if top_k is None:
        return mask.copy()
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("candidate_top_k must be positive or None")
    mask_csc, prior_csc = mask.tocsc(), prior.tocsc()
    if (mask_csc.shape != prior_csc.shape
            or not np.array_equal(mask_csc.indptr, prior_csc.indptr)
            or not np.array_equal(mask_csc.indices, prior_csc.indices)
            or not np.isfinite(prior_csc.data).all() or np.any(prior_csc.data < 0)):
        raise ValueError("mask and nonnegative finite prior must have identical sparse support")
    rows, cols = [], []
    for gene in range(mask.shape[1]):
        start, end = mask_csc.indptr[gene:gene + 2]
        regulators = mask_csc.indices[start:end]
        scores = prior_csc.data[start:end]
        if tf_names is not None or gene_names is not None:
            if tf_names is None or gene_names is None:
                raise ValueError("tf_names and gene_names must be provided together")
            target_name = str(gene_names[gene])
            keep = np.asarray([str(tf_names[t]) != target_name for t in regulators], dtype=bool)
            regulators, scores = regulators[keep], scores[keep]
        order = np.lexsort((regulators, -scores))[:top_k]
        rows.extend(regulators[order]); cols.extend([gene] * len(order))
    values = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((values, (rows, cols)), shape=mask.shape)


def candidate_edges(mask, tf_names, genes):
    coo = mask.tocoo()
    lookup = {g: i for i, g in enumerate(genes)}
    self_edge = np.fromiter((lookup.get(tf, -1) == g
                             for tf, g in zip(tf_names[coo.row], coo.col)), bool)
    edge_tf, edge_gene = coo.row[~self_edge], coo.col[~self_edge]
    order = np.lexsort((edge_tf, edge_gene))
    return edge_tf[order].astype(np.int64), edge_gene[order].astype(np.int64), int(self_edge.sum())


skeleton = load_skeleton
edges = candidate_edges


def transition_loss_components(observed, predicted, dt, pair_weight, q,
                               jitter_sigma, variance_floor=1e-6):
    """Return additive weighted numerator and denominator for exact epoch aggregation."""
    var = (q[None, :] * dt[:, None] + 2 * jitter_sigma ** 2 + variance_floor).clamp_min(variance_floor)
    per_pair = (.5 * (observed - predicted).square() / var + .5 * torch.log(var)).mean(dim=1)
    return (per_pair * pair_weight).sum(), pair_weight.sum()


def transition_nll(observed, predicted, dt, pair_weight, q,
                   jitter_sigma, variance_floor=1e-6):
    numerator, denominator = transition_loss_components(
        observed, predicted, dt, pair_weight, q, jitter_sigma, variance_floor)
    return numerator / denominator.clamp_min(1e-8)


def inv_softplus(x):
    return torch.where(x > 20, x, torch.log(torch.expm1(x.clamp_min(1e-8))))


class PeriodicStochasticGRN(nn.Module):
    def __init__(self, n_gene, edge_tf, edge_gene, initial_q, gene_chunk_size=64):
        super().__init__()
        self.n_gene, self.n_edges = int(n_gene), len(edge_tf)
        self.gene_chunk_size = int(gene_chunk_size)
        self.register_buffer("edge_tf", torch.as_tensor(edge_tf, dtype=torch.long), persistent=False)
        self.register_buffer("edge_gene", torch.as_tensor(edge_gene, dtype=torch.long), persistent=False)
        self.offset = np.r_[0, np.cumsum(np.bincount(edge_gene, minlength=n_gene))]
        self.basal = nn.Parameter(torch.zeros(n_gene))
        self.raw_delta = nn.Parameter(inv_softplus(torch.full((n_gene,), .1)))
        self.raw_q = nn.Parameter(inv_softplus(torch.as_tensor(
            np.maximum(initial_q, 1e-4), dtype=torch.float32)))
        self.beta0 = nn.Parameter(torch.zeros(self.n_edges))
        self.cos_h1 = nn.Parameter(torch.zeros(self.n_edges))
        self.sin_h1 = nn.Parameter(torch.zeros(self.n_edges))

    @property
    def delta(self):
        return F.softplus(self.raw_delta) + 1e-4

    @property
    def q(self):
        return F.softplus(self.raw_q) + 1e-6

    def forward(self, x, tf, phase_features, dt):
        regulation = torch.zeros_like(x)
        if phase_features.ndim == 1:
            cosine = torch.cos(phase_features)[:, None]
            sine = torch.sin(phase_features)[:, None]
        elif phase_features.ndim == 2 and phase_features.shape[1] == 2:
            cosine = phase_features[:, 0:1]
            sine = phase_features[:, 1:2]
        else:
            raise ValueError("phase_features must contain theta or expected cos/sin")
        n = len(x)
        for start in range(0, self.n_gene, self.gene_chunk_size):
            end = min(start + self.gene_chunk_size, self.n_gene)
            edge_start, edge_end = int(self.offset[start]), int(self.offset[end])
            if edge_start == edge_end:
                continue
            target = self.edge_gene[edge_start:edge_end]
            weight = (self.beta0[edge_start:edge_end][None, :]
                      + cosine * self.cos_h1[edge_start:edge_end][None, :]
                      + sine * self.sin_h1[edge_start:edge_end][None, :])
            regulation[:, start:end].scatter_add_(
                1, (target - start)[None, :].expand(n, -1),
                tf[:, self.edge_tf[edge_start:edge_end]] * weight)
        drift = self.basal[None, :] + regulation - self.delta[None, :] * x
        return drift * dt[:, None]

    def group_norm(self):
        return torch.sqrt(self.beta0.square() + self.cos_h1.square() + self.sin_h1.square())



def edge_score_components(beta0, beta_cos, beta_sin, edge_tf, edge_gene,
                          diffusion_q, tf_scale, tf_gene_indices, degradation=None):
    """Return raw and scale-corrected continuous edge summaries."""
    b0, bc, bs = (np.asarray(x, dtype=float) for x in (beta0, beta_cos, beta_sin))
    edge_tf, edge_gene = np.asarray(edge_tf, int), np.asarray(edge_gene, int)
    q = np.asarray(diffusion_q, dtype=float)
    scale = np.asarray(tf_scale, dtype=float)
    tf_gene = np.asarray(tf_gene_indices, dtype=int)
    raw_rms = np.sqrt(b0 * b0 + .5 * (bc * bc + bs * bs))
    raw_amplitude = np.hypot(bc, bs)
    factor = np.sqrt(q[tf_gene[edge_tf]] / q[edge_gene]) / scale[edge_tf]
    corrected = np.column_stack((b0, bc, bs)) * factor[:, None]
    dictys_rms = np.sqrt(corrected[:, 0] ** 2 + .5 * (corrected[:, 1] ** 2 + corrected[:, 2] ** 2))
    result = {"raw_rms": raw_rms, "raw_amplitude": raw_amplitude,
              "dictys_factor": factor, "dictys_coefficients": corrected,
              "dictys_rms": dictys_rms,
              "dictys_amplitude": np.hypot(corrected[:, 1], corrected[:, 2])}
    if degradation is not None:
        delta = np.asarray(degradation, dtype=float)
        stationary = q / (2 * delta)
        sfactor = np.sqrt(stationary[tf_gene[edge_tf]] / stationary[edge_gene]) / scale[edge_tf]
        scoef = np.column_stack((b0, bc, bs)) * sfactor[:, None]
        result.update(stationary_factor=sfactor,
                      stationary_coefficients=scoef,
                      stationary_rms=np.sqrt(scoef[:, 0] ** 2 + .5 * (scoef[:, 1] ** 2 + scoef[:, 2] ** 2)),
                      stationary_amplitude=np.hypot(scoef[:, 1], scoef[:, 2]))
    return result


def deterministic_top_fraction(score, fraction):
    """Select exactly the strongest fraction; ties use canonical edge index."""
    score = np.asarray(score, dtype=float)
    if not (0 < fraction <= 1):
        raise ValueError("sparsity fraction must be in (0, 1]")
    n = max(1, int(np.ceil(fraction * len(score))))
    order = np.lexsort((np.arange(len(score)), -score))
    selected = np.zeros(len(score), dtype=bool)
    selected[order[:n]] = True
    return selected


def score_from_parameter_archive(z):
    return edge_score_components(z["beta_e0"], z["fourier_cos"], z["fourier_sin"],
        z["edge_tf_indices"], z["edge_gene_indices"], z["diffusion_variance"],
        z["tf_scale"], z["tf_gene_indices"], z["degradation"])
