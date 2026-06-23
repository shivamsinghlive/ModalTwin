"""Latent alignment metric for synthetic data with known ground-truth factors.

Measures how well the learned shared latent z recovers the ground-truth factors
z_true that were used to generate the synthetic dataset.  A high R² indicates
that the model's latent space genuinely captures the underlying shared structure,
not just per-modality statistics.

Procedure
---------
1. Encode all validation samples using the full observed mask -> posterior mean μ.
2. Collect z_true from each batch (present only in synthetic datasets).
3. For each ground-truth factor j, find the learned dimension i with highest R².
   R² is computed manually (no sklearn) as:
       R²(y, ŷ) = 1 - SS_res / SS_tot
   where SS_res = Σ(y - ŷ)² and SS_tot = Σ(y - ȳ)².
   Here "ŷ" is the best linear fit of z[:, i] against z_true[:, j] (OLS in numpy).
4. Report mean R² and max R² across all ground-truth factors.

Returns {} for any dataset that does not contain z_true (e.g., real clinical data).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.base import MODALITIES, collate


def _r2_score(y: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R² between a target and a prediction."""
    ss_tot = ((y - y.mean()) ** 2).sum()
    if ss_tot == 0.0:
        # Constant target: R² is 1 if predictions also constant and equal, else 0.
        return 1.0 if np.allclose(y, y_pred) else 0.0
    ss_res = ((y - y_pred) ** 2).sum()
    return float(1.0 - ss_res / ss_tot)


def _best_r2_for_factor(z: np.ndarray, z_true_j: np.ndarray) -> float:
    """Find the learned z dimension that best linearly predicts ground-truth factor j.

    For each candidate dimension i, fit a simple OLS regression:
        z_true_j ≈ a * z[:, i] + b
    and compute R².  Return the maximum R² across all dimensions.

    Using OLS means the R² equals the squared Pearson correlation, which is a
    standard measure of linear alignment between two 1-D signals.
    """
    n_dims = z.shape[1]
    best = -np.inf

    for i in range(n_dims):
        z_i = z[:, i]
        # OLS: fit a * z_i + b minimising || z_true_j - (a*z_i + b) ||²
        # Closed-form: a = cov(z_i, z_true_j) / var(z_i), b = mean(z_true_j) - a*mean(z_i)
        var_i = np.var(z_i)
        if var_i < 1e-10:
            # Near-constant dimension cannot explain any variance.
            r2 = 0.0
        else:
            cov = np.mean((z_i - z_i.mean()) * (z_true_j - z_true_j.mean()))
            a = cov / var_i
            b = z_true_j.mean() - a * z_i.mean()
            y_pred = a * z_i + b
            r2 = _r2_score(z_true_j, y_pred)

        if r2 > best:
            best = r2

    return best


def latent_alignment_score(model, dataset, device: str = "cpu") -> dict:
    """Compute the latent alignment R² between learned z and ground-truth factors.

    Args:
        model:   A ModalTwin instance with an .encode(batch, mask) method.
        dataset: A MultimodalDataset.  Must contain "z_true" fields (synthetic data).
                 If z_true is absent, returns {}.
        device:  Torch device string.

    Returns:
        A dict with:
            "mean_r2": average best-R² across all ground-truth factors.
            "max_r2":  maximum best-R² across all ground-truth factors.
        or {} if the dataset has no z_true field.
    """
    model.eval()
    model.to(device)

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        collate_fn=collate,
    )

    all_z: list[np.ndarray] = []
    all_z_true: list[np.ndarray] = []

    try:
        with torch.no_grad():
            for batch in loader:
                # Return early if the first batch has no z_true.
                if "z_true" not in batch:
                    return {}

                # Move tensors to device.
                batch_dev = {
                    "ehr":   batch["ehr"].to(device),
                    "ts":    batch["ts"].to(device),
                    "img":   batch["img"].to(device),
                    "label": batch["label"].to(device),
                    "mask": {m: batch["mask"][m].to(device) for m in MODALITIES},
                }

                # Encode with the full observed mask -> posterior mean (no sampling).
                mu, _ = model.encode(batch_dev, batch_dev["mask"])

                all_z.append(mu.cpu().numpy())
                all_z_true.append(batch["z_true"].numpy())

    except (KeyError, AttributeError):
        # z_true missing or model lacks encode(); nothing to report.
        return {}

    if not all_z or not all_z_true:
        return {}

    z = np.concatenate(all_z, axis=0)           # [N, z_dim]
    z_true = np.concatenate(all_z_true, axis=0)  # [N, latent_factors]

    n_factors = z_true.shape[1]
    per_factor_r2 = np.array(
        [_best_r2_for_factor(z, z_true[:, j]) for j in range(n_factors)]
    )

    return {
        "mean_r2": float(per_factor_r2.mean()),
        "max_r2":  float(per_factor_r2.max()),
    }
