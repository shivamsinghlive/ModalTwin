"""Train ModalTwin and save a complete run report.

Every run automatically creates:
    results/<source>_<timestamp>/
        config.yaml        the config used
        training_log.csv   epoch-by-epoch losses
        metrics.json       consistency + TSTR scores
        report.md          human-readable summary
    data/generated/<source>_<timestamp>/
        twins.npz          generated digital twins
        synthetic_data.npz (synthetic runs only) the training data itself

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

from modaltwin.data.ptbxl import make_ptbxl
from modaltwin.data.synthetic import make_synthetic
from modaltwin.eval.consistency import cross_modal_consistency
from modaltwin.eval.tstr import tstr_score
from modaltwin.models.modaltwin import ModalTwin
from modaltwin.training.trainer import Trainer
from modaltwin.utils import load_config, set_seed
from modaltwin.utils.reporter import RunReporter

LOADERS = {
    "synthetic": lambda cfg, seed: make_synthetic(cfg, seed=seed),
    "ptbxl":     lambda cfg, seed: make_ptbxl(cfg, seed=seed),
}

N_TWINS = 2000   # number of twins to generate and save after training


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
        raise NotImplementedError(f"data.source='{source}' not implemented. Available: {list(LOADERS.keys())}")

    reporter = RunReporter(cfg, args.config)

    # ------------------------------------------------------------------ data
    train_ds, val_ds = LOADERS[source](cfg["data"], cfg["seed"])
    print(f"train={len(train_ds)}  val={len(val_ds)}")

    # save synthetic training data to disk so it can be inspected / reused
    if source == "synthetic":
        from modaltwin.data.base import collate
        batch = collate(train_ds.samples + val_ds.samples)
        np.savez_compressed(
            reporter.synthetic_data_path(),
            ehr   = batch["ehr"].numpy(),
            ts    = batch["ts"].numpy(),
            img   = batch["img"].numpy(),
            label = batch["label"].numpy(),
            z_true= batch["z_true"].numpy() if "z_true" in batch else np.array([]),
            mask_ehr = batch["mask"]["ehr"].numpy(),
            mask_ts  = batch["mask"]["ts"].numpy(),
            mask_img = batch["mask"]["img"].numpy(),
        )
        print(f"Synthetic training data saved -> {reporter.synthetic_data_path()}")

    # ----------------------------------------------------------------- model
    model = ModalTwin(cfg["data"], cfg["model"])
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ----------------------------------------------------------------- train
    Trainer(model, train_ds, val_ds, cfg["train"], device=device).fit(reporter=reporter)
    reporter.save_training_log()

    # ------------------------------------------------------------------ eval
    print("\n=== Cross-modal consistency ===")
    cons = cross_modal_consistency(model, n=cfg["eval"]["n_generate"], device=device)
    print(f"coherent={cons['coherent']:.3f}  shuffled={cons['shuffled']:.3f}  gap={cons['gap']:.3f}")

    print("\n=== TSTR downstream utility (feature=ehr) ===")
    tstr = tstr_score(model, train_ds, val_ds, feature="ehr", device=device)
    for k, v in tstr.items():
        print(f"  {k:12s}: {v:.3f}")

    reporter.save_metrics(cons, tstr)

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

    reporter.save_report(cons, tstr, args.n_twins)
    print(f"\nDone. All outputs in: results/{reporter.run_name}/")


if __name__ == "__main__":
    main()