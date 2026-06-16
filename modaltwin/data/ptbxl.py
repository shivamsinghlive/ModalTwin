"""PTB-XL dataset loader for ModalTwin.

PTB-XL gives: structured patient metadata (EHR) + 12-lead ECG (time series).
No imaging -> mask["img"] is always False.

Download from Kaggle:
    kaggle datasets download khyeh0719/ptb-xl-dataset
    (or: kaggle datasets download bjoernjostein/ptbxl-electrocardiography-12lead)
Unzip so the layout is:
    <root>/
        ptbxl_database.csv
        scp_statements.csv
        records100/       <- 100 Hz ECG signals
        records500/       <- 500 Hz ECG signals  (we use 100 Hz by default)

Usage in config:
    data:
      source: ptbxl
      ptbxl_root: data/raw/ptbxl
      ts_len: 1000        # 10 s @ 100 Hz
      ts_channels: 12     # 12-lead ECG
      ehr_dim: 16         # see _build_ehr_features()
      ...

Label: binary -- NORM (scp_codes contains NORM with likelihood>=50) vs ABNORM.
"""

from __future__ import annotations

import ast
import os

import numpy as np
import pandas as pd
import torch
import wfdb

from .base import MultimodalDataset


# ----------------------------------------------------------------- EHR features
def _safe_float(val, default: float) -> float:
    """Convert to float, falling back to default if None, NaN, or inf."""
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _build_ehr_features(row: pd.Series) -> np.ndarray:
    """Encode a PTB-XL metadata row as a fixed-dim float vector (ehr_dim=16).

    Features:
        0   : age / 100
        1   : sex  (0=M 1=F, 0.5=unknown)
        2   : height / 200
        3   : weight / 150
        4-15: 12 SCP super-class one-hots (NORM,MI,STTC,CD,HYP + 7 sub-class groups)
    """
    age    = _safe_float(row.get("age"), 50.0) / 100.0
    sex_raw = row.get("sex", None)
    sex    = 0.0 if sex_raw == 0 else (1.0 if sex_raw == 1 else 0.5)
    height = _safe_float(row.get("height"), 170.0) / 200.0
    weight = _safe_float(row.get("weight"), 70.0) / 150.0

    # Parse SCP codes dict string (stored as Python literal in CSV)
    try:
        scp = ast.literal_eval(row["scp_codes"]) if isinstance(row["scp_codes"], str) else {}
    except Exception:
        scp = {}

    # 12-dim SCP superclass encoding (presence, not likelihood)
    SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP", "LAFB", "IRBBB", "CLBBB", "CRBBB", "IVCD", "LVH", "RVH"]
    scp_vec = np.array([float(k in scp) for k in SUPERCLASSES], dtype=np.float32)

    feat = np.array([age, sex, height, weight], dtype=np.float32)
    return np.concatenate([feat, scp_vec])   # length 16


def _make_label(row: pd.Series) -> int:
    """NORM=0, any abnormality=1."""
    try:
        scp = ast.literal_eval(row["scp_codes"]) if isinstance(row["scp_codes"], str) else {}
    except Exception:
        scp = {}
    norm_likelihood = scp.get("NORM", 0)
    return 0 if norm_likelihood >= 50 else 1


# ---------------------------------------------------------------- signal loader
def _load_ecg(path_no_ext: str, ts_len: int, ts_channels: int) -> np.ndarray:
    """Load a WFDB record, truncate/pad to [ts_channels, ts_len]."""
    record = wfdb.rdrecord(path_no_ext)
    sig = record.p_signal                           # [samples, leads]
    sig = np.nan_to_num(sig, nan=0.0)
    # Take first ts_channels leads
    sig = sig[:, :ts_channels]
    if sig.shape[1] < ts_channels:                  # pad leads if fewer than expected
        sig = np.pad(sig, ((0, 0), (0, ts_channels - sig.shape[1])))
    # Truncate or pad to ts_len
    if sig.shape[0] >= ts_len:
        sig = sig[:ts_len, :]
    else:
        sig = np.pad(sig, ((0, ts_len - sig.shape[0]), (0, 0)))
    # Normalise each lead to zero mean, unit std
    std = sig.std(axis=0, keepdims=True)
    sig = sig / (std + 1e-6)
    return sig.T.astype(np.float32)                 # [ts_channels, ts_len]


# ---------------------------------------------------------------- main dataset
class PTBXLDataset(MultimodalDataset):
    def __init__(
        self,
        root: str,
        ts_len: int = 1000,
        ts_channels: int = 12,
        img_size: int = 32,
        sampling_rate: int = 100,
        val_fold: int = 10,
        split: str = "train",
        max_patients: int | None = None,
    ):
        super().__init__()
        db_path = os.path.join(root, "ptbxl_database.csv")
        if not os.path.exists(db_path):
            raise FileNotFoundError(
                f"ptbxl_database.csv not found in {root}.\n"
                "Download with: kaggle datasets download khyeh0719/ptb-xl-dataset\n"
                "then unzip into data/raw/ptbxl/"
            )
        df = pd.read_csv(db_path, index_col="ecg_id")

        # Train/val split using the official strat_fold column
        if split == "train":
            df = df[df["strat_fold"] != val_fold]
        else:
            df = df[df["strat_fold"] == val_fold]

        if max_patients:
            df = df.head(max_patients)

        rec_dir = f"records{sampling_rate}"

        for _, row in df.iterrows():
            ehr_feat = _build_ehr_features(row)
            label = _make_label(row)

            # ECG path stored as relative path without extension
            filename = row.get("filename_lr" if sampling_rate == 100 else "filename_hr", None)
            if filename is None:
                continue
            full_path = os.path.join(root, filename)
            try:
                ts = _load_ecg(full_path, ts_len, ts_channels)
            except Exception:
                continue

            self.samples.append({
                "ehr":   torch.from_numpy(ehr_feat),
                "ts":    torch.from_numpy(ts),
                "img":   torch.zeros(1, img_size, img_size),   # no imaging in PTB-XL
                "label": torch.tensor(label, dtype=torch.long),
                "mask":  {"ehr": True, "ts": True, "img": False},
            })


def make_ptbxl(cfg: dict, seed: int = 0):
    root = cfg["ptbxl_root"]
    ts_len = cfg.get("ts_len", 1000)
    ts_channels = cfg.get("ts_channels", 12)
    img_size = cfg.get("img_size", 32)
    max_patients = cfg.get("max_patients", None)

    train_ds = PTBXLDataset(root, ts_len, ts_channels, img_size, split="train", max_patients=max_patients)
    val_ds   = PTBXLDataset(root, ts_len, ts_channels, img_size, split="val",   max_patients=max_patients)

    print(f"PTB-XL  train={len(train_ds)}  val={len(val_ds)}")
    return train_ds, val_ds
