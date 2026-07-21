"""TSTR: Train-on-Synthetic, Test-on-Real -- the headline downstream-utility metric.

We train a simple downstream classifier (logistic regression on flattened EHR
features, as a stand-in for any clinical task) under three regimes and compare:

    TRTR : train on REAL train split          -> test on real  (the gold standard)
    TSTR : train on SYNTHETIC twins           -> test on real  (our generator)
    TSTR-impute : train on REAL-but-IMPUTED   -> test on real  (utility under missingness)

The paper's claim is that TSTR approaches TRTR even when training data is
incomplete. A small TRTR - TSTR gap == high digital-twin utility.

This module is modality-agnostic: pass `feature="ehr"` (default) or any modality;
features are flattened. Replace LogisticRegression with the real downstream task
model when moving to clinical endpoints.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..data.base import MODALITIES, collate


def _flat(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().reshape(x.shape[0], -1).numpy()


EVAL_BATCH = 256


def _to_device(batch: dict, device: str) -> dict:
    """Move all tensors in batch to device, handling nested mask dict."""
    return {
        k: ({mm: vv.to(device) if isinstance(vv, torch.Tensor) else vv
             for mm, vv in v.items()} if k == "mask" else v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def _slice_batch(batch: dict, start: int, end: int) -> dict:
    """Slice a collated batch along dimension 0."""
    out = {}
    for k, v in batch.items():
        if k == "mask":
            out["mask"] = {mm: vv[start:end] for mm, vv in v.items()}
        elif isinstance(v, torch.Tensor):
            out[k] = v[start:end]
        else:
            out[k] = v
    return out


def _real_xy(ds, feature: str):
    """Extract (X, y) for samples where `feature` modality is present."""
    batch = collate(ds.samples)
    present = batch["mask"][feature]
    X = _flat(batch[feature])[present.cpu().numpy()]
    y = batch["label"].cpu().numpy()[present.cpu().numpy()]
    return X, y


def _batched_generate(model, n, device):
    """Generate in chunks to avoid MPS OOM."""
    chunks = []
    for start in range(0, n, EVAL_BATCH):
        bs = min(EVAL_BATCH, n - start)
        chunks.append(model.generate(bs, device=device))
    merged = {}
    for key in chunks[0]:
        merged[key] = torch.cat([c[key].cpu() for c in chunks], dim=0)
    return merged


def _batched_impute(model, batch, device):
    """Impute in chunks to avoid MPS OOM."""
    N = batch["label"].shape[0]
    chunks = []
    for start in range(0, N, EVAL_BATCH):
        end = min(start + EVAL_BATCH, N)
        mini = _to_device(_slice_batch(batch, start, end), device)
        out = model.impute(mini)
        chunks.append({k: v.cpu() for k, v in out.items()})
    merged = {}
    for key in chunks[0]:
        merged[key] = torch.cat([c[key] for c in chunks], dim=0)
    return merged


@torch.no_grad()
def tstr_score(model, train_ds, test_ds, feature: str = "ehr", n_synth: int = 2000, device="cpu") -> dict:
    assert feature in MODALITIES
    model.eval()

    # --- real test set ---------------------------------------------------------
    Xte, yte = _real_xy(test_ds, feature)

    def _auc(clf, X, y):
        if len(np.unique(y)) < 2:
            return float("nan")
        p = clf.predict_proba(X)[:, 1]
        return float(roc_auc_score(y, p))

    results = {}

    # --- TRTR: train on real ---------------------------------------------------
    Xtr, ytr = _real_xy(train_ds, feature)
    if len(np.unique(ytr)) >= 2:
        clf = LogisticRegression(max_iter=500).fit(Xtr, ytr)
        results["trtr"] = _auc(clf, Xte, yte)

    # --- TSTR: train on synthetic twins ---------------------------------------
    gen = _batched_generate(model, n_synth, device)
    Xs = _flat(gen[feature])
    ys = gen["label"].detach().cpu().numpy()
    if len(np.unique(ys)) >= 2:
        clf = LogisticRegression(max_iter=500).fit(Xs, ys)
        results["tstr"] = _auc(clf, Xte, yte)

    # --- TSTR-impute: complete the real train set, then train -----------------
    btr = collate(train_ds.samples)
    imputed = _batched_impute(model, btr, device)
    Xi = _flat(imputed[feature])
    yi = btr["label"].cpu().numpy()
    if len(np.unique(yi)) >= 2:
        clf = LogisticRegression(max_iter=500).fit(Xi, yi)
        results["tstr_impute"] = _auc(clf, Xte, yte)

    if "trtr" in results and "tstr" in results:
        results["gap"] = results["trtr"] - results["tstr"]
    return results
