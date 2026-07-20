"""Fast smoke test: builds a tiny dataset, trains 2 epochs, runs all metrics.

    python -m pytest tests/test_smoke.py        (if pytest installed)
    python tests/test_smoke.py                  (plain run)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from modaltwin.data.synthetic import make_synthetic
from modaltwin.eval.consistency import cross_modal_consistency, cross_modal_consistency_real
from modaltwin.eval.privacy import membership_inference_score
from modaltwin.eval.dtw import dtw_score
from modaltwin.eval.imputation import imputation_score
from modaltwin.eval.latent_alignment import latent_alignment_score
from modaltwin.eval.mmd import mmd_score
from modaltwin.eval.tstr import tstr_score
from modaltwin.models.modaltwin import ModalTwin
from modaltwin.training.loss import elbo_loss, sample_drop_mask
from modaltwin.training.trainer import Trainer
from modaltwin.data.base import collate
from torch.utils.data import DataLoader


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
            "epochs": 2, "batch_size": 64, "lr": 1e-3,
            "kl_weight": 1.0, "beta_anneal_epochs": 0,
            "free_bits": 0.1,
            "modality_dropout": 0.5,
            "consistency_weight": 0.1,   # must be > 0 to test consistency loss fires
            "temperature": 0.07,
            "log_every": 1,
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

    # generation shapes
    twins = model.generate(16)
    assert twins["ehr"].shape == (16, cfg["data"]["ehr_dim"])
    assert twins["ts"].shape  == (16, 1, cfg["data"]["ts_len"])
    assert twins["img"].shape == (16, 1, 32, 32)

    # consistency loss fires (consistency_weight > 0 in config)
    loader = DataLoader(train_ds, batch_size=32, shuffle=False, collate_fn=collate)
    batch  = next(iter(loader))
    drop   = sample_drop_mask(batch["mask"], 0.5)
    out    = model(batch, drop_mask=drop)
    _, comps = elbo_loss(out, batch, cfg["train"])
    assert comps["consistency"] > 0, "consistency loss should fire when consistency_weight > 0"

    # E1-gen: generate-reencode consistency (secondary metric)
    cons = cross_modal_consistency(model, n=200)
    assert all(k in cons for k in ("coherent", "shuffled", "gap"))
    assert all(isinstance(v, float) for v in cons.values())

    # E1-real: single-modal PoE on real patients (primary metric)
    cons_real = cross_modal_consistency_real(model, val_ds, n=50)
    assert all(k in cons_real for k in ("coherent", "shuffled", "gap"))
    assert all(isinstance(v, float) for v in cons_real.values())

    # TSTR (EHR and TS)
    res_ehr = tstr_score(model, train_ds, val_ds, feature="ehr", n_synth=200)
    assert "tstr" in res_ehr or "trtr" in res_ehr

    res_ts = tstr_score(model, train_ds, val_ds, feature="ts", n_synth=200)
    assert "tstr" in res_ts or "trtr" in res_ts

    # DTW + MMD
    import numpy as np
    real_ts  = np.stack([val_ds[i]["ts"].numpy()  for i in range(min(50, len(val_ds)))])
    real_ehr = np.stack([val_ds[i]["ehr"].numpy() for i in range(min(50, len(val_ds)))])
    fake_ts  = twins["ts"].numpy()[:50]
    fake_ehr = twins["ehr"].numpy()[:50]
    dtw = dtw_score(real_ts, fake_ts, n_pairs=10)
    mmd = mmd_score(real_ehr, fake_ehr)
    assert isinstance(dtw, float) and dtw >= 0
    assert isinstance(mmd, float) and mmd >= 0

    # imputation E4
    imp = imputation_score(model, val_ds)
    assert set(imp.keys()) == {"ehr", "ts", "img"}

    # latent alignment (synthetic has z_true)
    la = latent_alignment_score(model, val_ds)
    assert "mean_r2" in la and "max_r2" in la

    # privacy E5: membership inference AUROC
    priv = membership_inference_score(model, train_ds, val_ds, cfg["train"])
    assert "auroc" in priv and isinstance(priv["auroc"], float)

    print("smoke OK:", cons_real, res_ehr)
    print("DTW:", dtw, "  MMD:", mmd)
    print("Imputation:", imp)
    print("Latent alignment:", la)
    print("Privacy:", priv)


if __name__ == "__main__":
    test_end_to_end()
    print("\nALL SMOKE CHECKS PASSED")
