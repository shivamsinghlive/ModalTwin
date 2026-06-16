"""Generate digital twins from a trained checkpoint and save a small preview.

Usage:
    python scripts/generate.py --config configs/default.yaml --ckpt checkpoints/modaltwin.pt --n 8
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modaltwin.models.modaltwin import ModalTwin
from modaltwin.utils import load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default="checkpoints/modaltwin.pt")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="samples")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    model = ModalTwin(cfg["data"], cfg["model"])
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()

    twins = model.generate(args.n)
    print(f"Generated {args.n} twins. Shapes:")
    for k in ("ehr", "ts", "img"):
        print(f"  {k}: {tuple(twins[k].shape)}")
    if "label" in twins:
        print(f"  labels: {twins['label'].tolist()}")

    # Save image previews if matplotlib is available
    try:
        import matplotlib.pyplot as plt

        os.makedirs(args.out, exist_ok=True)
        n = args.n
        fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))
        for i in range(n):
            axes[0, i].imshow(twins["img"][i, 0].numpy(), cmap="gray")
            axes[0, i].set_title(f"y={twins['label'][i].item()}")
            axes[0, i].axis("off")
            axes[1, i].plot(twins["ts"][i, 0].numpy())
            axes[1, i].axis("off")
        path = os.path.join(args.out, "twins.png")
        fig.tight_layout()
        fig.savefig(path, dpi=80)
        print(f"saved preview -> {path}")
    except ImportError:
        print("(matplotlib not installed; skipping preview image)")


if __name__ == "__main__":
    main()
