"""Bound inference memory without changing Tempo's sampled gene parameters."""
from __future__ import annotations

import functools


def install(cell_batch_size):
    import torch
    from power_spherical.distributions import HypersphericalUniform
    from tempo import compute_cell_posterior

    if cell_batch_size < 1:
        raise ValueError("Posterior cell batch size must be positive")
    original = compute_cell_posterior.compute_cell_posterior

    @functools.wraps(original)
    def batched(gene_X, log_L, num_grid_points, prior_theta_euclid_dist,
                mu_sampled, A_sampled, phi_sampled, Q_sampled=None,
                B_sampled=None, use_nb=True, log_mean_log_disp_coef=None):
        arguments = dict(num_grid_points=num_grid_points,
                         prior_theta_euclid_dist=prior_theta_euclid_dist,
                         mu_sampled=mu_sampled, A_sampled=A_sampled,
                         phi_sampled=phi_sampled, Q_sampled=Q_sampled,
                         B_sampled=B_sampled, use_nb=use_nb,
                         log_mean_log_disp_coef=log_mean_log_disp_coef)
        if torch.is_grad_enabled() or len(gene_X) <= cell_batch_size:
            return original(gene_X=gene_X, log_L=log_L, **arguments)
        if prior_theta_euclid_dist.__class__ is not HypersphericalUniform:
            raise ValueError("Batched inference requires the frozen uniform cell prior")
        return torch.cat([
            original(gene_X=gene_X[start:start + cell_batch_size],
                     log_L=log_L[start:start + cell_batch_size], **arguments)
            for start in range(0, len(gene_X), cell_batch_size)
        ], dim=0)

    compute_cell_posterior.compute_cell_posterior = batched
    return original, batched
