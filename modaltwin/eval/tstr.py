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


def _real_xy(ds, feature: str):
    """Extract (X, y) for samples where `feature` modality is present."""
    batch = collate(ds.samples)
    present = batch["mask"][feature]
    X = _flat(batch[feature])[present.numpy()]
    y = batch["label"].numpy()[present.numpy()]
    return X, y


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
    gen = model.generate(n_synth, device=device)
    Xs = _flat(gen[feature])
    ys = gen["label"].detach().cpu().numpy()
    if len(np.unique(ys)) >= 2:
        clf = LogisticRegression(max_iter=500).fit(Xs, ys)
        results["tstr"] = _auc(clf, Xte, yte)

    # --- TSTR-impute: complete the real train set, then train -----------------
    btr = collate(train_ds.samples)
    imputed = model.impute(btr)
    Xi = _flat(imputed[feature])  # imputed for ALL patients regardless of missingness
    yi = btr["label"].numpy()
    if len(np.unique(yi)) >= 2:
        clf = LogisticRegression(max_iter=500).fit(Xi, yi)
        results["tstr_impute"] = _auc(clf, Xte, yte)

    if "trtr" in results and "tstr" in results:
        results["gap"] = results["trtr"] - results["tstr"]
    return results
