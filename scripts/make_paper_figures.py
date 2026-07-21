"""Generate paper figures: consistency bar chart + t-SNE latent visualization.

Saves to paper/figures/:
    consistency_bar.pdf   — ablation consistency gap comparison
    tsne_latent.pdf       — t-SNE of single-modal PoE encodings (colored by modality)

Usage:
    python scripts/make_paper_figures.py --config configs/symile.yaml \
        --ckpt checkpoints/modaltwin_symile.pt
"""

from __future__ import annotations

import argparse
import os
import random
import sys

os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modaltwin.data.base import MODALITIES, collate
from modaltwin.models.modaltwin import ModalTwin
from modaltwin.utils import load_config, set_seed

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "paper", "figures")


# ─────────────────────────────────────── Figure 1: Consistency Bar Chart

def make_consistency_bar():
    """Bar chart comparing consistency gap across ablation configs."""
    labels = [
        "Full\nModalTwin",
        "No\n$\\mathcal{L}_{consist}$",
        "No modality\ndropout",
        "3×IndepVAE\n(no shared z)",
    ]
    gaps = [0.0777, 0.0057, 0.0049, 0.0045]
    colors = ["#2ecc71", "#e74c3c", "#e74c3c", "#e74c3c"]
    edge_colors = ["#27ae60", "#c0392b", "#c0392b", "#c0392b"]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    bars = ax.bar(range(len(labels)), gaps, color=colors, edgecolor=edge_colors,
                  linewidth=1.2, width=0.6, zorder=3)

    for bar, val in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Cross-Modal Consistency Gap (E1-real)", fontsize=9)
    ax.set_ylim(0, max(gaps) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    ax.axhline(y=gaps[0], color="#27ae60", linestyle="--", alpha=0.4, zorder=1)
    ax.annotate(f"13.6× gap", xy=(0.5, gaps[0] * 0.55),
                fontsize=8, color="#555555", ha="center",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1),
                xytext=(1.5, gaps[0] * 0.7))

    plt.tight_layout()
    pdf_path = os.path.join(OUT_DIR, "consistency_bar.pdf")
    png_path = os.path.join(OUT_DIR, "consistency_bar.png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=200)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    print(f"Saved -> {pdf_path}")
    plt.close(fig)


# ─────────────────────────────────────── Figure 2: t-SNE Latent Space

@torch.no_grad()
def make_tsne(cfg, ckpt_path, n_patients=200):
    """t-SNE of single-modal PoE encodings, colored by modality."""
    set_seed(cfg["seed"])
    device = "cpu"  # t-SNE input is small, CPU is fine

    from modaltwin.data.symile import SymileMIMICDataset
    dc = cfg["data"]
    val_ds = SymileMIMICDataset(
        dc["data_dir"], "val",
        ts_subsample=dc.get("ts_subsample", 10),
        img_size=dc.get("img_resize", 64),
    )

    model = ModalTwin(cfg["data"], cfg["model"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    indices = list(range(len(val_ds)))
    if len(indices) > n_patients:
        indices = random.sample(indices, n_patients)

    batch = collate([val_ds[i] for i in indices])
    B = len(indices)

    def _to_dev(v):
        return v.to(device) if isinstance(v, torch.Tensor) else v

    batch_dev = {
        k: ({mm: _to_dev(vv) for mm, vv in v.items()} if k == "mask" else _to_dev(v))
        for k, v in batch.items()
    }

    all_z = []
    all_modality = []
    all_patient = []

    for m in MODALITIES:
        single_mask = {
            mm: (batch_dev["mask"][mm] if mm == m
                 else torch.zeros(B, dtype=torch.bool, device=device))
            for mm in MODALITIES
        }
        mu, _ = model.encode(batch_dev, single_mask)
        mu_np = mu.cpu().numpy()
        all_z.append(mu_np)
        all_modality.extend([m] * B)
        all_patient.extend(list(range(B)))

    Z = np.vstack(all_z)  # (3*B, z_dim)

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    Z2 = tsne.fit_transform(Z)

    mod_colors = {"ehr": "#4C72B0", "ts": "#55A868", "img": "#C44E52"}
    mod_labels = {"ehr": "EHR", "ts": "ECG", "img": "CXR"}

    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    # Draw thin lines connecting same-patient points across modalities
    n_show_lines = min(50, B)
    for pid in range(n_show_lines):
        pts = []
        for m_idx in range(3):
            pts.append(Z2[m_idx * B + pid])
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], color="#cccccc", linewidth=0.4, zorder=1)

    # Scatter each modality
    for m_idx, m in enumerate(MODALITIES):
        start = m_idx * B
        end = start + B
        ax.scatter(Z2[start:end, 0], Z2[start:end, 1],
                   c=mod_colors[m], label=mod_labels[m],
                   s=15, alpha=0.6, edgecolors="white", linewidths=0.3, zorder=2)

    ax.legend(fontsize=9, loc="upper right", framealpha=0.8)
    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)

    plt.tight_layout()
    pdf_path = os.path.join(OUT_DIR, "tsne_latent.pdf")
    png_path = os.path.join(OUT_DIR, "tsne_latent.png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=200)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    print(f"Saved -> {pdf_path}")
    plt.close(fig)


# ─────────────────────────────────────── Figure 3: Training Curves

def make_training_curves():
    """Plot training loss components from most recent training log."""
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    # Find most recent symile run
    candidates = sorted(
        [d for d in os.listdir(results_dir) if d.startswith("symile_")],
        reverse=True,
    )
    if not candidates:
        print("No training logs found, skipping training curves.")
        return

    import csv
    log_path = os.path.join(results_dir, candidates[0], "training_log.csv")
    if not os.path.exists(log_path):
        print(f"No training_log.csv in {candidates[0]}, skipping.")
        return

    epochs, recon, kl, cons, val_loss = [], [], [], [], []
    with open(log_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            recon.append(float(row.get("recon", 0)) if row.get("recon") else
                         sum(float(row.get(f"recon_{m}", 0)) for m in ["ehr", "ts", "img"]))
            kl.append(float(row.get("kl", 0)))
            cons.append(float(row.get("cons", row.get("consistency", 0))))
            val_loss.append(float(row.get("val_loss", 0)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))

    # Left: loss components
    ax1.plot(epochs, recon, label="Reconstruction", color="#4C72B0", linewidth=1.5)
    ax1.plot(epochs, kl, label="KL divergence", color="#C44E52", linewidth=1.5)
    ax1.plot(epochs, cons, label="InfoNCE consistency", color="#DD8452", linewidth=1.5)
    ax1.set_xlabel("Epoch", fontsize=9)
    ax1.set_ylabel("Loss", fontsize=9)
    ax1.legend(fontsize=7.5, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(alpha=0.2)
    ax1.set_title("Training Loss Components", fontsize=10)

    # Right: train vs val
    ax2.plot(epochs, [r + k + c for r, k, c in zip(recon, kl, cons)],
             label="Train total", color="#2ecc71", linewidth=1.5)
    ax2.plot(epochs, val_loss, label="Validation", color="#e74c3c", linewidth=1.5)
    ax2.set_xlabel("Epoch", fontsize=9)
    ax2.set_ylabel("Total Loss", fontsize=9)
    ax2.legend(fontsize=7.5, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(alpha=0.2)
    ax2.set_title("Train vs Validation Loss", fontsize=10)

    plt.tight_layout()
    pdf_path = os.path.join(OUT_DIR, "training_curves.pdf")
    png_path = os.path.join(OUT_DIR, "training_curves.png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=200)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    print(f"Saved -> {pdf_path}")
    plt.close(fig)


# ─────────────────────────────────────── main

def main():
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("--config", default="configs/symile.yaml")
    parser.add_argument("--ckpt", default="checkpoints/modaltwin_symile.pt")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    print("=== Figure: Consistency Bar Chart ===")
    make_consistency_bar()

    print("\n=== Figure: t-SNE Latent Space ===")
    cfg = load_config(args.config)
    make_tsne(cfg, args.ckpt, n_patients=200)

    print("\n=== Figure: Training Curves ===")
    make_training_curves()

    print("\nAll figures saved to paper/figures/")


if __name__ == "__main__":
    main()
