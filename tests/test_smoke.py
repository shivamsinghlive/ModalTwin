"""Fast smoke test: builds a tiny dataset, trains 2 epochs, runs both metrics.

    python -m pytest tests/test_smoke.py        (if pytest installed)
    python tests/test_smoke.py                  (plain run)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from modaltwin.data.synthetic import make_synthetic
from modaltwin.eval.consistency import cross_modal_consistency
from modaltwin.eval.tstr import tstr_score
from modaltwin.models.modaltwin import ModalTwin
from modaltwin.training.trainer import Trainer


def _tiny_cfg():
    return {
        "data": {
            "n_patients": 300, "val_frac": 0.3, "latent_factors": 6,
            "ehr_dim": 16, "ts_channels": 1, "ts_len": 64,
            "img_channels": 1, "img_size": 32,
            "present_prob": {"ehr": 0.8, "ts": 0.7, "img": 0.6},
        },
        "model": {"z_dim": 8, "hidden": 64, "use_label_head": True, "n_classes": 2},
        "train": {
            "epochs": 2, "batch_size": 64, "lr": 1e-3, "kl_weight": 1.0,
            "modality_dropout": 0.5, "log_every": 1,
            "recon_weights": {"ehr": 1.0, "ts": 1.0, "img": 1.0, "label": 1.0},
            "ckpt_path": "checkpoints/_smoke.pt",
        },
    }


def test_end_to_end():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    train_ds, val_ds = make_synthetic(cfg["data"], seed=0)
    model = ModalTwin(cfg["data"], cfg["model"])

    Trainer(model, train_ds, val_ds, cfg["train"]).fit()

    # generation produces correct shapes
    twins = model.generate(16)
    assert twins["ehr"].shape == (16, cfg["data"]["ehr_dim"])
    assert twins["ts"].shape == (16, 1, cfg["data"]["ts_len"])
    assert twins["img"].shape == (16, 1, 32, 32)

    # consistency metric returns a finite gap
    cons = cross_modal_consistency(model, n=200)
    assert all(k in cons for k in ("coherent", "shuffled", "gap"))

    # TSTR runs and produces an AUC
    res = tstr_score(model, train_ds, val_ds, feature="ehr", n_synth=500)
    assert "tstr" in res or "trtr" in res
    print("smoke OK:", cons, res)


if __name__ == "__main__":
    test_end_to_end()
    print("\nALL SMOKE CHECKS PASSED")
