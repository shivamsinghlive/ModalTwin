"""Train ModalTwin and save a complete run report.

Every run automatically creates:
    results/<source>_<timestamp>/
        config.yaml          the config used
        training_log.csv     epoch-by-epoch losses (incl. consistency + beta)
        metrics.json         all evaluation scores
        report.md            human-readable summary
    data/generated/<source>_<timestamp>/
        twins.npz            generated digital twins
        synthetic_data.npz   (synthetic runs only) training data

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/ptbxl.yaml
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modaltwin.data.synthetic import make_synthetic
from modaltwin.eval.consistency import cross_modal_consistency, cross_modal_consistency_real
from modaltwin.eval.dtw import dtw_score
from modaltwin.eval.imputation import imputation_score
from modaltwin.eval.latent_alignment import latent_alignment_score
from modaltwin.eval.mmd import mmd_score
from modaltwin.eval.privacy import membership_inference_score
from modaltwin.eval.tstr import tstr_score
from modaltwin.models.modaltwin import ModalTwin
from modaltwin.training.trainer import Trainer
from modaltwin.utils import load_config, set_seed
from modaltwin.utils.reporter import RunReporter

N_TWINS = 2000


def _load_ptbxl(cfg, seed):
    from modaltwin.data.ptbxl import make_ptbxl
    return make_ptbxl(cfg, seed=seed)


def _load_symile(cfg, seed):
    from modaltwin.data.symile import make_symile
    return make_symile(cfg, seed=seed)


LOADERS = {
    "synthetic": lambda cfg, seed: make_synthetic(cfg, seed=seed),
    "ptbxl":     _load_ptbxl,
    "symile":    _load_symile,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n_twins", type=int, default=N_TWINS)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = cfg["device"]

    source = cfg["data"]["source"]
    if source not in LOADERS:
        raise NotImplementedError(
            f"data.source='{source}' not implemented. Available: {list(LOADERS.keys())}"
        )

    reporter = RunReporter(cfg, args.config)

    # ------------------------------------------------------------------ data
    train_ds, val_ds = LOADERS[source](cfg["data"], cfg["seed"])
    print(f"train={len(train_ds)}  val={len(val_ds)}")

    if source == "synthetic":
        from modaltwin.data.base import collate
        batch = collate(train_ds.samples + val_ds.samples)
        np.savez_compressed(
            reporter.synthetic_data_path(),
            ehr    = batch["ehr"].numpy(),
            ts     = batch["ts"].numpy(),
            img    = batch["img"].numpy(),
            label  = batch["label"].numpy(),
            z_true = batch["z_true"].numpy() if "z_true" in batch else np.array([]),
            mask_ehr = batch["mask"]["ehr"].numpy(),
            mask_ts  = batch["mask"]["ts"].numpy(),
            mask_img = batch["mask"]["img"].numpy(),
        )
        print(f"Synthetic training data -> {reporter.synthetic_data_path()}")

    # ----------------------------------------------------------------- model
    model = ModalTwin(cfg["data"], cfg["model"])
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ----------------------------------------------------------------- train
    Trainer(model, train_ds, val_ds, cfg["train"], device=device).fit(reporter=reporter)
    reporter.save_training_log()

    # ------------------------------------------------------------------ eval
    metrics: dict = {}

    # Primary metric: real patients, single-modal encoding — not affected by decoder quality
    print("\n=== Cross-modal consistency [real-data, E1-real] ===")
    cons_real = cross_modal_consistency_real(model, val_ds, n=500, device=device)
    metrics["consistency_real"] = cons_real
    print(f"  coherent={cons_real['coherent']:.4f}  shuffled={cons_real['shuffled']:.4f}  gap={cons_real['gap']:.4f}")

    # Secondary: generate-and-reencode (confounded by decoder quality at 64x64)
    print("\n=== Cross-modal consistency [generate-reencode, E1-gen] ===")
    cons = cross_modal_consistency(model, n=cfg["eval"]["n_generate"], device=device)
    metrics["consistency"] = cons
    print(f"  coherent={cons['coherent']:.4f}  shuffled={cons['shuffled']:.4f}  gap={cons['gap']:.4f}")

    print("\n=== TSTR downstream utility (EHR feature) ===")
    tstr_ehr = tstr_score(model, train_ds, val_ds, feature="ehr", device=device)
    metrics["tstr_ehr"] = tstr_ehr
    for k, v in tstr_ehr.items():
        print(f"  {k:14s}: {v:.4f}")

    print("\n=== TSTR downstream utility (TS feature) ===")
    tstr_ts = tstr_score(model, train_ds, val_ds, feature="ts", device=device)
    metrics["tstr_ts"] = tstr_ts
    for k, v in tstr_ts.items():
        print(f"  {k:14s}: {v:.4f}")

    print("\n=== Per-modality fidelity (DTW + MMD) ===")
    twins_for_eval = model.generate(min(500, cfg["eval"]["n_generate"]), device=device)
    real_ts  = np.stack([val_ds[i]["ts"].numpy()  for i in range(len(val_ds))])
    real_ehr = np.stack([val_ds[i]["ehr"].numpy() for i in range(len(val_ds))])
    fake_ts  = twins_for_eval["ts"].cpu().numpy()
    fake_ehr = twins_for_eval["ehr"].cpu().numpy()

    dtw = dtw_score(real_ts, fake_ts, n_pairs=200)
    mmd = mmd_score(real_ehr, fake_ehr)
    metrics["dtw"] = dtw
    metrics["mmd"] = mmd
    print(f"  DTW (TS)  : {dtw:.6f}  (lower = fake TS closer to real)")
    print(f"  MMD² (EHR): {mmd:.6f}  (lower = distributions more similar)")

    print("\n=== Missing modality imputation quality (E4) ===")
    impute = imputation_score(model, val_ds, device=device)
    metrics["imputation"] = impute
    for m, v in impute.items():
        print(f"  held-out {m}: MSE = {v:.6f}")

    if source == "synthetic":
        print("\n=== Latent alignment (z vs z_true) ===")
        la = latent_alignment_score(model, val_ds, device=device)
        metrics["latent_align"] = la
        if la:
            print(f"  mean R²={la['mean_r2']:.4f}  max R²={la['max_r2']:.4f}")
        else:
            print("  (z_true not available — skipped)")

    print("\n=== Privacy audit — membership inference (E5) ===")
    privacy = membership_inference_score(model, train_ds, val_ds, cfg["train"], device=device)
    metrics["privacy"] = privacy
    print(f"  {privacy['interpretation']}")

    reporter.save_metrics(metrics)

    # ---------------------------------------------------------- save twins
    print(f"\nGenerating {args.n_twins} digital twins ...")
    twins = model.generate(args.n_twins, device=device)
    np.savez_compressed(
        reporter.twins_path(),
        ehr   = twins["ehr"].numpy(),
        ts    = twins["ts"].numpy(),
        img   = twins["img"].numpy(),
        label = twins["label"].numpy(),
        z     = twins["z"].numpy(),
    )
    print(f"Twins saved -> {reporter.twins_path()}")

    reporter.save_report(metrics, args.n_twins)
    print(f"\nDone. All outputs in: results/{reporter.run_name}/")


if __name__ == "__main__":
    main()
