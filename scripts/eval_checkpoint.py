"""Evaluate a saved ModalTwin checkpoint without retraining.

Loads checkpoints/modaltwin_symile.pt (or --ckpt path), runs all evaluation
metrics, and writes metrics.json to the run directory.

Usage:
    python scripts/eval_checkpoint.py --config configs/symile.yaml
    python scripts/eval_checkpoint.py --config configs/symile.yaml \
        --ckpt checkpoints/modaltwin_symile.pt \
        --run_dir results/symile_20260717_120837
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modaltwin.eval.consistency import cross_modal_consistency, cross_modal_consistency_real
from modaltwin.eval.dtw import dtw_score
from modaltwin.eval.imputation import imputation_score
from modaltwin.eval.mmd import mmd_score
from modaltwin.eval.privacy import membership_inference_score
from modaltwin.eval.tstr import tstr_score
from modaltwin.models.modaltwin import ModalTwin
from modaltwin.utils import load_config, set_seed


def _load_symile(cfg, seed):
    from modaltwin.data.symile import make_symile
    return make_symile(cfg, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",  default="configs/symile.yaml")
    ap.add_argument("--ckpt",    default="checkpoints/modaltwin_symile.pt")
    ap.add_argument("--run_dir", default=None,
                    help="Where to write metrics.json (defaults to newest results/symile_* dir)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = cfg.get("device", "cpu")

    # Locate run_dir
    run_dir = args.run_dir
    if run_dir is None:
        candidates = sorted(
            [d for d in os.listdir("results") if d.startswith("symile_")],
            reverse=True,
        )
        if not candidates:
            raise RuntimeError("No results/symile_* directory found. Pass --run_dir explicitly.")
        run_dir = os.path.join("results", candidates[0])
    print(f"Writing results to: {run_dir}")

    # Load data
    train_ds, val_ds = _load_symile(cfg["data"], cfg["seed"])
    print(f"train={len(train_ds)}  val={len(val_ds)}")

    # Load model
    ckpt = torch.load(args.ckpt, map_location=device)
    model = ModalTwin(cfg["data"], cfg["model"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint: {args.ckpt}")

    metrics: dict = {}

    print("\n=== Cross-modal consistency [real-data, E1-real] ===")
    cons_real = cross_modal_consistency_real(model, val_ds, n=500, device=device)
    metrics["consistency_real"] = cons_real
    print(f"  coherent={cons_real['coherent']:.4f}  shuffled={cons_real['shuffled']:.4f}  gap={cons_real['gap']:.4f}")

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
    twins_eval = model.generate(500, device=device)
    real_ts  = np.stack([val_ds[i]["ts"].numpy()  for i in range(len(val_ds))])
    real_ehr = np.stack([val_ds[i]["ehr"].numpy() for i in range(len(val_ds))])
    fake_ts  = twins_eval["ts"].cpu().numpy()
    fake_ehr = twins_eval["ehr"].cpu().numpy()
    dtw = dtw_score(real_ts, fake_ts, n_pairs=200)
    mmd = mmd_score(real_ehr, fake_ehr)
    metrics["dtw"] = dtw
    metrics["mmd"] = mmd
    print(f"  DTW (TS)  : {dtw:.6f}")
    print(f"  MMD² (EHR): {mmd:.6f}")

    print("\n=== Missing modality imputation quality (E4) ===")
    impute = imputation_score(model, val_ds, device=device)
    metrics["imputation"] = impute
    for m, v in impute.items():
        print(f"  held-out {m}: MSE = {v:.6f}")

    print("\n=== Privacy audit — membership inference (E5) ===")
    privacy = membership_inference_score(
        model, train_ds, val_ds, cfg["train"], device=device
    )
    metrics["privacy"] = privacy
    print(f"  {privacy['interpretation']}")

    out_path = os.path.join(run_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved -> {out_path}")


if __name__ == "__main__":
    main()
