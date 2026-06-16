"""Synthetic multimodal generator with a KNOWN shared latent factor.

This is the primary development & validation harness. A single hidden factor
`s ~ N(0, I_k)` per patient drives all three modalities, so cross-modal
consistency has ground truth: a correct model should recover a `z` from any
subset of modalities that agrees with `s`, and twins it generates should be
internally coherent.

The binary label `y` is also a deterministic function of `s`, which lets us run
TSTR (train-on-synthetic, test-on-real) downstream-utility evaluation.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import MultimodalDataset


def _build_projections(rng: np.random.Generator, k: int, cfg: dict) -> dict:
    """Fixed random read-out maps from the shared factor s -> each modality."""
    return {
        "W_ehr": rng.normal(size=(cfg["ehr_dim"], k)) / np.sqrt(k),
        # time-series: each factor controls amplitude/phase of a sinusoidal component
        "ts_freqs": rng.uniform(1.0, 8.0, size=k),
        "ts_amp": rng.normal(size=k) / np.sqrt(k),
        # image: factors control position & intensity of a Gaussian blob
        "img_w": rng.normal(size=(2, k)) / np.sqrt(k),   # -> (cx, cy) offsets
    }


def _make_one(s: np.ndarray, P: dict, cfg: dict, rng: np.random.Generator) -> dict:
    k = s.shape[0]

    # --- EHR: linear read-out + tanh squashing + noise -------------------------
    ehr = np.tanh(P["W_ehr"] @ s) + 0.1 * rng.normal(size=cfg["ehr_dim"])

    # --- Time series: sum of factor-driven sinusoids ---------------------------
    L = cfg["ts_len"]
    t = np.linspace(0, 2 * np.pi, L)
    ts = np.zeros(L)
    for j in range(k):
        ts += P["ts_amp"][j] * s[j] * np.sin(P["ts_freqs"][j] * t)
    ts += 0.05 * rng.normal(size=L)
    ts = ts[None, :]  # [1, L]

    # --- Image: Gaussian blob whose centre & brightness depend on s ------------
    H = W = cfg["img_size"]
    off = np.tanh(P["img_w"] @ s)            # in (-1, 1)
    cx = (off[0] * 0.5 + 0.5) * (W - 1)
    cy = (off[1] * 0.5 + 0.5) * (H - 1)
    bright = 0.5 + 0.5 * np.tanh(s.mean())
    yy, xx = np.mgrid[0:H, 0:W]
    sigma = H / 6.0
    img = bright * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    img = np.clip(img + 0.02 * rng.normal(size=(H, W)), 0.0, 1.0)
    img = img[None, :, :]  # [1, H, W]

    # --- Label: deterministic function of the shared factor --------------------
    label = int(s[0] > 0)

    return {
        "ehr": torch.from_numpy(ehr).float(),
        "ts": torch.from_numpy(ts).float(),
        "img": torch.from_numpy(img).float(),
        "label": torch.tensor(label, dtype=torch.long),
        "z_true": torch.from_numpy(s).float(),
    }


class SyntheticMultimodal(MultimodalDataset):
    def __init__(self, cfg: dict, n_patients: int, seed: int = 0, present_prob: dict | None = None):
        super().__init__()
        rng = np.random.default_rng(seed)
        k = cfg["latent_factors"]
        P = _build_projections(rng, k, cfg)
        present_prob = present_prob or {"ehr": 1.0, "ts": 1.0, "img": 1.0}

        for _ in range(n_patients):
            s = rng.normal(size=k)
            sample = _make_one(s, P, cfg, rng)
            # impose partial observability; guarantee at least one present modality
            while True:
                mask = {m: bool(rng.random() < present_prob[m]) for m in ("ehr", "ts", "img")}
                if any(mask.values()):
                    break
            sample["mask"] = mask
            self.samples.append(sample)


def make_synthetic(cfg: dict, seed: int = 0):
    """Build train/val synthetic datasets from a config dict (the `data` block)."""
    n = cfg["n_patients"]
    n_val = int(n * cfg["val_frac"])
    full = SyntheticMultimodal(cfg, n, seed=seed, present_prob=cfg["present_prob"])
    train = MultimodalDataset()
    val = MultimodalDataset()
    train.samples = full.samples[n_val:]
    val.samples = full.samples[:n_val]
    return train, val
