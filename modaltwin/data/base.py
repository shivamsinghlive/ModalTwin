"""Shared data interface for ModalTwin.

Every dataset (synthetic, PTB-XL, Chest X-ray, MIMIC) yields samples in the SAME
dict format so the model never needs to know where the data came from:

    {
        "ehr":   FloatTensor [ehr_dim],
        "ts":    FloatTensor [ts_channels, ts_len],
        "img":   FloatTensor [img_channels, H, W],
        "label": LongTensor  []                      (scalar class id)
        "mask":  {"ehr": bool, "ts": bool, "img": bool}   # True == modality is PRESENT
        # optional, synthetic only:
        "z_true": FloatTensor [latent_factors]
    }

Missing modalities are still returned as zero tensors of the correct shape (so
batching works), but their mask entry is False and they are ignored by the loss.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

MODALITIES = ("ehr", "ts", "img")


class MultimodalDataset(Dataset):
    """Base class. Subclasses fill `self.samples` (a list of the dicts above)."""

    def __init__(self):
        self.samples: list[dict] = []

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def collate(batch: list[dict]) -> dict:
    """Collate a list of sample dicts into a batched dict.

    Returns tensors stacked along dim 0, plus `mask` as a dict of bool tensors
    of shape [B]. `z_true` is included only if every sample has it.
    """
    out: dict = {}
    out["ehr"] = torch.stack([b["ehr"] for b in batch], dim=0).float()
    out["ts"] = torch.stack([b["ts"] for b in batch], dim=0).float()
    out["img"] = torch.stack([b["img"] for b in batch], dim=0).float()
    out["label"] = torch.stack([torch.as_tensor(b["label"]) for b in batch], dim=0).long()
    out["mask"] = {
        m: torch.tensor([bool(b["mask"][m]) for b in batch], dtype=torch.bool)
        for m in MODALITIES
    }
    if all("z_true" in b for b in batch):
        out["z_true"] = torch.stack([b["z_true"] for b in batch], dim=0).float()
    return out
