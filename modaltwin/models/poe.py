"""Product-of-Experts (PoE) latent aggregation.

This is the heart of how ModalTwin handles partial observability. Each present
modality contributes a Gaussian "expert" q(z | x_m) = N(mu_m, var_m). The joint
posterior over the present subset is their product, which for Gaussians is again
Gaussian with precision-weighted mean:

    precision_joint = sum_m precision_m   (+ prior precision)
    mu_joint        = (sum_m precision_m * mu_m) / precision_joint

A standard-normal prior expert N(0, I) is always included (precision 1), which
keeps the posterior well-defined even when ZERO modalities are present (it then
falls back to the prior) -- exactly the behaviour we want for generation.

Absent modalities are masked out by zeroing their precision, so the SAME code
path serves any combination of present/missing modalities.
"""

from __future__ import annotations

import torch


def product_of_experts(
    mus: torch.Tensor,        # [M, B, z]  expert means
    logvars: torch.Tensor,    # [M, B, z]  expert log-variances
    present: torch.Tensor,    # [M, B]     1.0 if expert active else 0.0
    include_prior: bool = True,
    eps: float = 1e-8,
):
    """Return (mu_joint, logvar_joint), each [B, z]."""
    # precision (inverse variance) of each expert; masked experts -> 0 precision
    precision = torch.exp(-logvars) * present.unsqueeze(-1)        # [M, B, z]
    sum_prec = precision.sum(dim=0)                                # [B, z]
    weighted_mu = (mus * precision).sum(dim=0)                     # [B, z]

    if include_prior:
        # prior N(0, I): precision 1, mean 0 (adds nothing to weighted_mu)
        sum_prec = sum_prec + 1.0

    var_joint = 1.0 / (sum_prec + eps)
    mu_joint = weighted_mu * var_joint
    logvar_joint = torch.log(var_joint + eps)
    return mu_joint, logvar_joint
