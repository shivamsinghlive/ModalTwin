"""Symile-MIMIC data loader for ModalTwin.

Loads the pre-processed numpy arrays from the Symile-MIMIC dataset
(symile-mimic-a-multimodal-clinical-dataset-of-chest-x-rays-
electrocardiograms-and-blood-labs-from-mimic-iv-1.0.0).

Expected directory layout::

    <data_dir>/
        data_npy/
            train/
                cxr_train.npy               [N, 3, 320, 320]  ImageNet-normalised
                ecg_train.npy               [N, 1, 5000, 12]  range [-1, 1]
                labs_percentiles_train.npy  [N, 50]           range [0, 1]
                labs_missingness_train.npy  [N, 50]           binary int64
            val/  (same pattern, suffix _val)
            test/ (same pattern, suffix _test)
        train.csv, val.csv, test.csv       CheXpert label columns

EHR representation:
    labs_percentiles (50 dims) + labs_missingness cast to float (50 dims) = 100-dim vector.

ECG reshape:
    (N, 1, 5000, 12)  →  squeeze dim-1, transpose  →  (N, 12, T)
    where T = 5000 // ts_subsample.

CXR:
    ImageNet-normalised input is denormalised back to [0, 1] so the existing
    BCE reconstruction loss and sigmoid decoder require no changes.
    Optional bilinear downsampling to a smaller img_size (e.g. 64) for CPU runs.

Labels (binary):
    0 = "No Finding" (normal)
    1 = any CheXpert pathology present
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .base import MultimodalDataset

# ImageNet stats used when Symile-MIMIC pre-processed the CXR images.
_IMGNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMGNET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _denorm_cxr(cxr: np.ndarray) -> np.ndarray:
    """ImageNet-normalised float32 [N,3,H,W] → [0,1] float32 [N,3,H,W]."""
    return np.clip(cxr * _IMGNET_STD[None] + _IMGNET_MEAN[None], 0.0, 1.0)


def _resize_cxr(cxr: np.ndarray, target: int) -> np.ndarray:
    """Bilinear resize [N,3,H,W] float32 numpy → [N,3,target,target]."""
    t = torch.from_numpy(cxr)
    t = F.interpolate(t, size=(target, target), mode="bilinear", align_corners=False)
    return t.numpy()


class SymileMIMICDataset(MultimodalDataset):
    """Symile-MIMIC trimodal dataset split for ModalTwin.

    Args:
        data_dir:     Root of the Symile-MIMIC dataset (contains data_npy/ and *.csv).
        split:        One of "train", "val", "test".
        ts_subsample: Integer stride for temporal subsampling of ECG.
                      1 = keep all 5000 steps (memory-intensive on CPU).
                      10 = 500 steps (good balance for CPU experiments).
        img_size:     Resize CXR to this square resolution. None keeps 320×320.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        ts_subsample: int = 10,
        img_size: int | None = 64,
    ):
        super().__init__()

        npy_dir = os.path.join(data_dir, "data_npy", split)
        csv_path = os.path.join(data_dir, f"{split}.csv")

        # ---- raw loads ----
        cxr      = np.load(os.path.join(npy_dir, f"cxr_{split}.npy"))            # [N,3,320,320]
        ecg      = np.load(os.path.join(npy_dir, f"ecg_{split}.npy"))            # [N,1,5000,12]
        labs_pct = np.load(os.path.join(npy_dir, f"labs_percentiles_{split}.npy"))  # [N,50]
        labs_mis = np.load(os.path.join(npy_dir, f"labs_missingness_{split}.npy")).astype(np.float32)  # [N,50]
        df       = pd.read_csv(csv_path)

        # ---- ECG: [N,1,5000,12] → [N,12,T] ----
        ecg = ecg.squeeze(1).transpose(0, 2, 1)          # [N, 12, 5000]
        if ts_subsample > 1:
            ecg = ecg[:, :, ::ts_subsample]              # [N, 12, 5000//ts_subsample]

        # ---- CXR: denormalise → [0,1], optionally resize ----
        cxr = _denorm_cxr(cxr)
        if img_size is not None and img_size != 320:
            cxr = _resize_cxr(cxr, img_size)

        # ---- EHR: concat percentiles + missingness flags → [N,100] ----
        ehr = np.concatenate([labs_pct, labs_mis], axis=1)

        # ---- binary label: 0=normal, 1=any pathology ----
        labels = (df["No Finding"] != 1.0).astype(np.int64).values

        # ---- build sample list ----
        N = len(df)
        for i in range(N):
            self.samples.append(
                {
                    "ehr":   torch.from_numpy(ehr[i]).float(),
                    "ts":    torch.from_numpy(ecg[i]).float(),
                    "img":   torch.from_numpy(cxr[i]).float(),
                    "label": torch.tensor(int(labels[i]), dtype=torch.long),
                    # All modalities present for every Symile-MIMIC patient.
                    # Per-patient clinical missingness is encoded inside the EHR feature
                    # vector (50-dim binary flags); modality-level dropout is handled
                    # stochastically by the Trainer (modality_dropout config param).
                    "mask":  {"ehr": True, "ts": True, "img": True},
                }
            )


def make_symile(cfg: dict, seed: int = 0) -> tuple[SymileMIMICDataset, SymileMIMICDataset]:
    """Factory expected by train.py.  Returns (train_ds, val_ds).

    Reads from cfg keys:
        data_dir     – absolute path to the Symile-MIMIC root directory
        ts_subsample – ECG temporal stride (default 10)
        img_size     – target CXR resolution (default 64)
    """
    data_dir     = cfg["data_dir"]
    ts_subsample = cfg.get("ts_subsample", 10)
    img_size     = cfg.get("img_resize", 64)

    train_ds = SymileMIMICDataset(data_dir, "train", ts_subsample=ts_subsample, img_size=img_size)
    val_ds   = SymileMIMICDataset(data_dir, "val",   ts_subsample=ts_subsample, img_size=img_size)
    return train_ds, val_ds
