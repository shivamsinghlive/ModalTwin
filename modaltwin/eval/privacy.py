"""Membership inference attack for privacy evaluation (Paper E5).

VAEs tend to assign higher ELBO to training samples than to held-out samples,
because the model has partially memorised its training set.  This gap can be
exploited as a membership oracle: given a sample, use the ELBO as the "membership
score" and classify train (member) vs. val (non-member).

We measure the AUROC of this attack:
  - AUROC ≈ 0.5  => random-chance attack => model did NOT memorise training data.
  - AUROC ≈ 1.0  => near-perfect attack  => strong privacy risk.

A well-regularised VAE with sufficient dropout and a reasonably large dataset
should sit below 0.55.  Scores above 0.65 are considered a significant risk.

Implementation notes
--------------------
- ELBO score = -total_loss (higher is better / more likely member).
- We use the elbo_loss function from training.loss, which is the same objective
  used during training.  The model's drop mask is disabled (no modality dropout),
  so every present modality contributes to the posterior.
- AUROC is computed manually via the trapezoidal rule over the ROC curve — no
  sklearn dependency.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.base import MODALITIES, collate
from ..training.loss import elbo_loss


def _compute_elbo_scores(model, dataset, cfg_train: dict, device: str) -> np.ndarray:
    """Run inference over a dataset and return the ELBO score for each sample.

    Higher ELBO (= lower total loss) is used as the membership score.
    """
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False,
        collate_fn=collate,
    )

    scores: list[float] = []

    with torch.no_grad():
        for batch in loader:
            batch_dev = {
                "ehr":   batch["ehr"].to(device),
                "ts":    batch["ts"].to(device),
                "img":   batch["img"].to(device),
                "label": batch["label"].to(device),
                "mask": {m: batch["mask"][m].to(device) for m in MODALITIES},
            }

            # Forward pass with no modality dropout (drop_mask=None).
            model_out = model(batch_dev, drop_mask=None)

            # Use the training KL weight (no annealing during eval).
            kl_weight = cfg_train["kl_weight"]
            free_bits = cfg_train.get("free_bits", 0.0)

            # Build a per-sample loss rather than a batch mean so we can assign
            # a score to each individual sample.
            # We call elbo_loss and negate the batch-mean total as a proxy.
            # For per-sample granularity we re-derive the key terms below.

            present = batch_dev["mask"]
            recon = model_out["recon"]
            w = cfg_train["recon_weights"]
            mu, logvar = model_out["mu"], model_out["logvar"]

            import torch.nn.functional as F

            # Per-sample reconstruction losses (mean over feature dims, zero for absent).
            def _per_sample_recon(pred, target, present_m, kind):
                """Per-sample recon loss; returns [B] tensor."""
                if kind == "mse":
                    err = F.mse_loss(pred, target, reduction="none")
                else:  # bce
                    err = F.binary_cross_entropy(pred, target, reduction="none")
                # Flatten and average over feature dims -> [B].
                err = err.flatten(1).mean(dim=1)
                # Zero out absent samples so they don't contribute.
                return err * present_m.float()

            l_ehr = _per_sample_recon(recon["ehr"], batch_dev["ehr"], present["ehr"], "mse")
            l_ts  = _per_sample_recon(recon["ts"],  batch_dev["ts"],  present["ts"],  "mse")
            l_img = _per_sample_recon(recon["img"], batch_dev["img"], present["img"], "bce")

            # Per-sample KL divergence with optional free-bits regularisation.
            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # [B, z]
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_per_sample = kl_per_dim.sum(dim=1)  # [B]

            # Combine into a per-sample ELBO (lower = worse fit for that sample).
            total_per_sample = (
                w["ehr"] * l_ehr
                + w["ts"] * l_ts
                + w["img"] * l_img
                + kl_weight * kl_per_sample
            )  # [B]

            # ELBO score = negative loss; higher is better and signals membership.
            elbo_per_sample = -total_per_sample.cpu().numpy()
            scores.extend(elbo_per_sample.tolist())

    return np.array(scores, dtype=np.float64)


def _auroc_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute AUROC via the trapezoidal rule without sklearn.

    Args:
        scores: Membership scores (higher => predict member).
        labels: Binary labels, 1 = member (train), 0 = non-member (val).

    Returns:
        AUROC as a float in [0, 1].
    """
    # Sort by descending score so we sweep from the most confident predictions.
    order = np.argsort(-scores)
    sorted_labels = labels[order]

    n_pos = labels.sum()
    n_neg = len(labels) - n_pos

    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Accumulate TP and FP counts to trace the ROC curve.
    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)

    tpr = tp / n_pos
    fpr = fp / n_neg

    # Prepend the origin (0, 0) for a complete ROC curve.
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])

    # Trapezoidal integration.
    auroc = float(np.trapz(tpr, fpr))
    return auroc


def _interpret(auroc: float) -> str:
    """Return a human-readable privacy interpretation for the AUROC."""
    if np.isnan(auroc):
        return "AUROC undefined (single class in data)"
    if auroc < 0.55:
        return f"AUROC={auroc:.3f}: < 0.55 = private (no significant memorisation)"
    if auroc < 0.65:
        return f"AUROC={auroc:.3f}: 0.55-0.65 = moderate risk (mild memorisation)"
    return f"AUROC={auroc:.3f}: > 0.65 = high risk (strong memorisation, privacy concern)"


def membership_inference_score(
    model,
    train_ds,
    val_ds,
    cfg_train: dict,
    device: str = "cpu",
) -> dict:
    """Estimate privacy leakage via a black-box membership inference attack.

    Uses the model's ELBO as the membership score: higher ELBO signals that the
    model "knows" the sample well (i.e., it may have memorised it).

    Args:
        model:      A ModalTwin instance.
        train_ds:   Training dataset (member samples, label=1).
        val_ds:     Validation dataset (non-member samples, label=0).
        cfg_train:  Training config dict; must contain "kl_weight" and
                    "recon_weights"; optionally "free_bits".
        device:     Torch device string.

    Returns:
        A dict with:
            "auroc":          float in [0, 1].  0.5 = private, 1.0 = memorised.
            "interpretation": human-readable risk string.
    """
    model.eval()
    model.to(device)

    # Score members (training set, label=1).
    train_scores = _compute_elbo_scores(model, train_ds, cfg_train, device)
    train_labels = np.ones(len(train_scores), dtype=np.int32)

    # Score non-members (validation set, label=0).
    val_scores = _compute_elbo_scores(model, val_ds, cfg_train, device)
    val_labels = np.zeros(len(val_scores), dtype=np.int32)

    # Concatenate and compute AUROC.
    all_scores = np.concatenate([train_scores, val_scores])
    all_labels = np.concatenate([train_labels, val_labels])

    auroc = _auroc_from_scores(all_scores, all_labels)
    interpretation = _interpret(auroc)

    return {
        "auroc": auroc,
        "interpretation": interpretation,
    }
