"""Generate digital twins from a trained checkpoint and save them to disk.

Saves a compressed numpy archive to data/generated/<run_name>/twins.npz
containing all modalities + labels, ready for downstream ML.

Usage:
    python scripts/save_twins.py --config configs/default.yaml --n 2000
    python scripts/save_twins.py --config configs/ptbxl.yaml   --n 5000
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modaltwin.models.modaltwin import ModalTwin
from modaltwin.utils import load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",  default="configs/default.yaml")
    ap.add_argument("--ckpt",    default=None, help="override checkpoint path from config")
    ap.add_argument("--n",       type=int, default=2000, help="number of twins to generate")
    ap.add_argument("--out_dir", default="data/generated", help="output folder")
    ap.add_argument("--name",    default=None, help="subfolder name (defaults to config source)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    ckpt_path = args.ckpt or cfg["train"]["ckpt_path"]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run training first: python scripts/train.py --config <config>"
        )

    model = ModalTwin(cfg["data"], cfg["model"])
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()

    print(f"Generating {args.n} twins from {ckpt_path} ...")
    twins = model.generate(args.n)

    run_name = args.name or cfg["data"]["source"]
    out_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "twins.npz")

    np.savez_compressed(
        out_path,
        ehr   = twins["ehr"].numpy(),            # [N, ehr_dim]
        ts    = twins["ts"].numpy(),             # [N, ts_channels, ts_len]
        img   = twins["img"].numpy(),            # [N, img_channels, H, W]
        label = twins["label"].numpy(),          # [N]
        z     = twins["z"].numpy(),              # [N, z_dim]  (the shared latent)
    )

    print(f"Saved {args.n} twins -> {out_path}")
    print(f"  ehr   : {twins['ehr'].shape}")
    print(f"  ts    : {twins['ts'].shape}")
    print(f"  img   : {twins['img'].shape}")
    print(f"  label : {twins['label'].shape}  (classes: {twins['label'].unique().tolist()})")
    print(f"  z     : {twins['z'].shape}")
    print()
    print("Load them back with:")
    print(f"  data = np.load('{out_path}')")
    print(f"  ehr, ts, img, label = data['ehr'], data['ts'], data['img'], data['label']")


if __name__ == "__main__":
    main()
