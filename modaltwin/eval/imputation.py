"""Missing modality imputation quality metric (Paper E4).

For each modality m, we hide it from the model and measure how well the model
reconstructs it from the other two modalities.  This evaluates cross-modal
imputation quality rather than reconstruction from one's own modality.

Evaluation is only performed on samples that satisfy two criteria:
  - The held-out modality is PRESENT in the ground truth (so we have a target).
  - At least one OTHER modality is present (so imputation is actually possible).

The score for each modality is the mean squared error between the model's
imputed reconstruction and the ground-truth data.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from ..data.base import MODALITIES, collate


def imputation_score(model, val_ds, device: str = "cpu") -> dict:
    """Compute per-modality imputation MSE.

    For each held-out modality m, the model receives a modified batch where
    mask[m] is forced to False (so the PoE encoder cannot use modality m).
    It then calls model.impute() which returns the posterior-mean reconstruction.
    MSE is computed only over samples where the original mask[m] was True AND at
    least one other modality was available as input.

    Args:
        model:  A ModalTwin instance with an .impute(batch) -> dict method.
        val_ds: A MultimodalDataset (or any dataset yielding standard sample dicts).
        device: Torch device string ("cpu" or "cuda").

    Returns:
        A dict with keys "ehr", "ts", "img", each mapping to a float MSE value.
        If no valid samples exist for a modality, the value is float("nan").
    """
    model.eval()
    model.to(device)

    loader = DataLoader(
        val_ds,
        batch_size=128,
        shuffle=False,
        collate_fn=collate,
    )

    # Accumulate sum-of-squared-errors and sample counts per modality.
    sse = {m: 0.0 for m in MODALITIES}
    counts = {m: 0 for m in MODALITIES}

    with torch.no_grad():
        for batch in loader:
            # Move all tensors in the batch to the target device.
            batch_dev = {
                "ehr":   batch["ehr"].to(device),
                "ts":    batch["ts"].to(device),
                "img":   batch["img"].to(device),
                "label": batch["label"].to(device),
                "mask": {m: batch["mask"][m].to(device) for m in MODALITIES},
            }

            for held_out in MODALITIES:
                # Build a modified mask that hides the held-out modality so that the
                # PoE posterior is formed only from the other two modalities.
                modified_mask = {
                    m: (batch_dev["mask"][m] if m != held_out
                        else torch.zeros_like(batch_dev["mask"][m]))
                    for m in MODALITIES
                }

                # Identify samples where imputation is meaningful:
                #   1. held-out modality is present in the original data (ground truth exists).
                #   2. at least one OTHER modality is present (imputation is possible).
                original_present = batch_dev["mask"][held_out]  # [B] bool
                others_present = torch.zeros(
                    original_present.shape[0], dtype=torch.bool, device=device
                )
                for other in MODALITIES:
                    if other != held_out:
                        others_present = others_present | batch_dev["mask"][other]

                valid = original_present & others_present  # [B] bool
                if valid.sum() == 0:
                    continue  # no usable samples in this batch for this modality

                # Create the modified batch and run imputation.
                modified_batch = {**batch_dev, "mask": modified_mask}
                recon = model.impute(modified_batch)  # dict of reconstructed tensors

                # Compute squared errors only over the valid samples.
                pred = recon[held_out][valid]          # [N_valid, ...]
                target = batch_dev[held_out][valid]    # [N_valid, ...]

                # Flatten spatial / channel dims before averaging.
                sq_err = ((pred - target) ** 2).flatten(1).mean(dim=1)  # [N_valid]
                sse[held_out] += sq_err.sum().item()
                counts[held_out] += valid.sum().item()

    # Convert accumulated errors to MSE; return NaN when no valid samples exist.
    result = {}
    for m in MODALITIES:
        if counts[m] > 0:
            result[m] = sse[m] / counts[m]
        else:
            result[m] = float("nan")

    return result
