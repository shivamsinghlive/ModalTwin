"""Partial-observability ELBO with modality-dropout + contrastive consistency.

Training objective (per batch):

    L = sum_{m present} w_m * recon_m(x_m, x_hat_m)
      + w_label * CE(y, y_hat)                          (if label head)
      + beta * KL( q(z | encoded subset) || N(0, I) )
      + lambda * L_consistency                           (InfoNCE, same-patient pairs)

L_consistency: for each pair of modalities (m1, m2), the per-modality encoder
means of the SAME patient are treated as positive pairs; cross-patient pairs are
negatives. This enforces agreement in latent space before PoE fusion.

Reconstruction is scored over EVERY present modality, but the posterior is formed
only from the NON-dropped present subset -- so when a modality is dropped from the
encoder its reconstruction term becomes a pure cross-modal imputation loss.
"""

from __future__ import annotations

import random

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
        mods = list(MODALITIES)
        random.shuffle(mods)   # avoid always restoring the first modality (EHR bias)
        for m in mods:
            restore = need_fix & present[m]
            drop[m] = drop[m] & ~restore
            need_fix = need_fix & ~restore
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
    err = err.flatten(1).mean(dim=1)   # [B]
    return (err * per).sum() / per.sum()


def consistency_loss(
    modal_mu: dict[str, torch.Tensor],
    present: dict[str, torch.Tensor],
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE contrastive loss between per-modality latent means.

    For each modality pair (m1, m2) we form:
      - positive pairs: (mu_m1[i], mu_m2[i]) -- same patient i
      - negative pairs: (mu_m1[i], mu_m2[j]) -- different patients i ≠ j

    Only samples where BOTH modalities are present contribute to the loss.
    """
    device = next(iter(modal_mu.values())).device
    total = torch.zeros((), device=device)
    count = 0

    pairs = [("ehr", "ts"), ("ehr", "img"), ("ts", "img")]
    for m1, m2 in pairs:
        both = present[m1] & present[m2]
        if both.sum() < 2:          # need at least 2 samples for negatives
            continue

        z1 = F.normalize(modal_mu[m1][both], dim=-1)   # [N, z_dim]
        z2 = F.normalize(modal_mu[m2][both], dim=-1)

        sim = torch.mm(z1, z2.t()) / temperature        # [N, N]
        N = sim.shape[0]
        labels = torch.arange(N, device=device)

        # symmetric InfoNCE
        loss = (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels)) / 2
        total = total + loss
        count += 1

    return total / max(count, 1)


def elbo_loss(model_out: dict, batch: dict, cfg: dict, beta: float | None = None):
    """Return (total_loss, components_dict).

    Args:
        beta: KL weight for this step (supports beta-annealing from the trainer).
              Defaults to cfg["kl_weight"] if not provided.
    """
    if beta is None:
        beta = cfg["kl_weight"]

    present = batch["mask"]
    recon = model_out["recon"]
    w = cfg["recon_weights"]

    l_ehr = _masked_recon(recon["ehr"], batch["ehr"], present["ehr"], "mse")
    l_ts  = _masked_recon(recon["ts"],  batch["ts"],  present["ts"],  "mse")
    l_img = _masked_recon(recon["img"], batch["img"], present["img"], "bce")

    # KL with free-bits: each latent dim is allowed `free_bits` nats "for free"
    mu, logvar = model_out["mu"], model_out["logvar"]
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())   # [B, z]
    free_bits = cfg.get("free_bits", 0.0)
    if free_bits > 0:
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    kl = kl_per_dim.sum(dim=1).mean()

    total = w["ehr"] * l_ehr + w["ts"] * l_ts + w["img"] * l_img + beta * kl
    comps = {
        "ehr": l_ehr.item(), "ts": l_ts.item(),
        "img": l_img.item(), "kl": kl.item(), "beta": beta,
    }

    if "label" in recon:
        l_label = F.cross_entropy(recon["label"], batch["label"])
        total = total + w.get("label", 1.0) * l_label
        comps["label"] = l_label.item()

    # Contrastive cross-modal consistency loss
    l_consistency = torch.zeros((), device=mu.device)
    lam = cfg.get("consistency_weight", 0.0)
    if lam > 0 and "modal_mu" in model_out:
        temp = cfg.get("temperature", 0.07)
        l_consistency = consistency_loss(model_out["modal_mu"], present, temp)
        total = total + lam * l_consistency
    comps["consistency"] = l_consistency.item()

    comps["total"] = total.item()
    return total, comps
