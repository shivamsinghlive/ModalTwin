"""Partial-observability ELBO with modality-dropout for cross-modal imputation.

Objective (per batch):

    L = sum_{m present} w_m * recon_m(x_m, x_hat_m)
      + w_label * CE(y, y_hat)                    (if label head)
      + beta * KL( q(z | encoded subset) || N(0, I) )

Crucial detail: reconstruction is scored over EVERY present modality, but the
posterior is formed only from the NON-dropped present subset. So when a present
modality is dropped from the encoder, its reconstruction term becomes a pure
cross-modal imputation loss (predict it from the others). This is what trains the
model to fill in missing modalities at inference time.

Reconstruction losses are masked per-sample and averaged over present samples
only, so missing modalities never contribute spurious gradient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.base import MODALITIES


def sample_drop_mask(present: dict[str, torch.Tensor], p: float) -> dict[str, torch.Tensor]:
    """For each present modality, independently drop it from the encoder w.p. p.

    Guarantees at least one present modality survives per sample (otherwise the
    posterior would collapse to the prior and there'd be nothing to encode).
    """
    B = next(iter(present.values())).shape[0]
    device = next(iter(present.values())).device
    drop = {m: (torch.rand(B, device=device) < p) & present[m] for m in MODALITIES}

    # ensure survivors: if all present modalities were dropped for a sample,
    # un-drop a random present one.
    present_count = torch.stack([present[m].float() for m in MODALITIES], 0).sum(0)
    survive_count = torch.stack(
        [(present[m] & ~drop[m]).float() for m in MODALITIES], 0
    ).sum(0)
    need_fix = (present_count > 0) & (survive_count == 0)  # [B]
    if need_fix.any():
        for m in MODALITIES:
            # restore the first present modality for the broken samples
            restore = need_fix & present[m]
            drop[m] = drop[m] & ~restore
            need_fix = need_fix & ~present[m]  # only restore one
    return drop


def _masked_recon(pred, target, present_m, kind: str):
    """Mean reconstruction loss over present samples only. Returns scalar tensor."""
    if present_m.sum() == 0:
        return pred.new_zeros(())
    per = present_m.float()
    if kind == "mse":
        err = F.mse_loss(pred, target, reduction="none")
    elif kind == "bce":
        err = F.binary_cross_entropy(pred, target, reduction="none")
    else:
        raise ValueError(kind)
    # average over feature dims, then mask over batch, then mean over present
    err = err.flatten(1).mean(dim=1)            # [B]
    return (err * per).sum() / per.sum()


def elbo_loss(model_out: dict, batch: dict, cfg: dict):
    """Return (total_loss, components_dict)."""
    present = batch["mask"]
    recon = model_out["recon"]
    w = cfg["recon_weights"]

    l_ehr = _masked_recon(recon["ehr"], batch["ehr"], present["ehr"], "mse")
    l_ts = _masked_recon(recon["ts"], batch["ts"], present["ts"], "mse")
    l_img = _masked_recon(recon["img"], batch["img"], present["img"], "bce")

    # KL( N(mu, var) || N(0, I) ), with optional FREE-BITS to prevent posterior
    # collapse: each latent dim is allowed `free_bits` nats "for free", so the
    # optimiser cannot trivially drive KL (and thus the information in z) to zero.
    mu, logvar = model_out["mu"], model_out["logvar"]
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())   # [B, z]
    free_bits = cfg.get("free_bits", 0.0)
    if free_bits > 0:
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    kl = kl_per_dim.sum(dim=1).mean()

    total = w["ehr"] * l_ehr + w["ts"] * l_ts + w["img"] * l_img + cfg["kl_weight"] * kl

    comps = {"ehr": l_ehr.item(), "ts": l_ts.item(), "img": l_img.item(), "kl": kl.item()}

    if "label" in recon:
        l_label = F.cross_entropy(recon["label"], batch["label"])
        total = total + w.get("label", 1.0) * l_label
        comps["label"] = l_label.item()

    comps["total"] = total.item()
    return total, comps
