"""Generate ModalTwin architecture diagram.

Saves paper/figures/arch.pdf (and arch.png for quick preview).

Usage:
    python scripts/make_figure.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ── layout constants ──────────────────────────────────────────────────────────
FIG_W, FIG_H = 10, 5.5
PAD = 0.15

# column x-centres
X_ENC   = 1.5    # encoder column
X_INFONCE = 3.1  # InfoNCE gathering
X_POE   = 4.5    # PoE fusion
X_Z     = 5.8    # latent z
X_DEC   = 8.0    # decoder column

# row y-centres (3 modalities)
Y_EHR = 4.0
Y_ECG = 2.75
Y_CXR = 1.5

Y_POE  = (Y_EHR + Y_CXR) / 2   # vertical centre of PoE box
Y_Z    = Y_POE

BOX_W_ENC = 1.6
BOX_H     = 0.55
BOX_W_DEC = 1.4
BOX_W_POE = 0.9
BOX_W_Z   = 0.65

# ── colours ──────────────────────────────────────────────────────────────────
C_EHR  = "#4C72B0"   # blue
C_ECG  = "#55A868"   # green
C_CXR  = "#C44E52"   # red
C_POE  = "#8172B2"   # purple
C_Z    = "#CCB974"   # gold
C_DEC  = "#64B5CD"   # teal
C_CONS = "#DD8452"   # orange for InfoNCE arrows
C_KL   = "#937860"   # brown for KL
C_TEXT = "#1a1a1a"

ALPHA_BOX = 0.18
EDGE_LW   = 1.4


def _box(ax, cx, cy, w, h, color, label, sublabel=None, bold=False):
    rect = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.04",
        linewidth=EDGE_LW,
        edgecolor=color,
        facecolor=color,
        alpha=ALPHA_BOX,
    )
    ax.add_patch(rect)
    fs = 7.5 if sublabel else 8.5
    weight = "bold" if bold else "normal"
    ax.text(cx, cy + (0.10 if sublabel else 0), label,
            ha="center", va="center", fontsize=fs,
            color=color, fontweight=weight)
    if sublabel:
        ax.text(cx, cy - 0.14, sublabel,
                ha="center", va="center", fontsize=6.5, color=C_TEXT, alpha=0.7)


def _arrow(ax, x0, y0, x1, y1, color="#555555", lw=1.2, style="->", alpha=1.0,
           connectionstyle="arc3,rad=0.0"):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            alpha=alpha,
            connectionstyle=connectionstyle,
        ),
    )


def _curved_arrow(ax, x0, y0, x1, y1, color, lw=1.2, rad=0.25):
    _arrow(ax, x0, y0, x1, y1, color=color, lw=lw,
           connectionstyle=f"arc3,rad={rad}")


def make_figure():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")

    # ── Input labels ─────────────────────────────────────────────────────────
    ax.text(0.25, Y_EHR, "EHR\n(100d)", ha="center", va="center",
            fontsize=7, color=C_EHR, fontstyle="italic")
    ax.text(0.25, Y_ECG, "ECG\n(12×500)", ha="center", va="center",
            fontsize=7, color=C_ECG, fontstyle="italic")
    ax.text(0.25, Y_CXR, "CXR\n(3×64²)", ha="center", va="center",
            fontsize=7, color=C_CXR, fontstyle="italic")

    # ── Input → Encoder arrows ────────────────────────────────────────────────
    for y, c in [(Y_EHR, C_EHR), (Y_ECG, C_ECG), (Y_CXR, C_CXR)]:
        _arrow(ax, 0.55, y, X_ENC - BOX_W_ENC / 2 - 0.05, y, color=c)

    # ── Encoder boxes ─────────────────────────────────────────────────────────
    _box(ax, X_ENC, Y_EHR, BOX_W_ENC, BOX_H, C_EHR, "MLP Encoder", "3-layer + LN")
    _box(ax, X_ENC, Y_ECG, BOX_W_ENC, BOX_H, C_ECG, "TCN Encoder", "dilations 1/2/4/8")
    _box(ax, X_ENC, Y_CXR, BOX_W_ENC, BOX_H, C_CXR, "ResNet-18", "stride-1 adapt.")

    # ── μ labels after encoders ───────────────────────────────────────────────
    for y, c, sym in [(Y_EHR, C_EHR, "μ_e"), (Y_ECG, C_ECG, "μ_s"), (Y_CXR, C_CXR, "μ_v")]:
        ax.text(X_ENC + BOX_W_ENC / 2 + 0.18, y, sym,
                ha="left", va="center", fontsize=7.5, color=c, fontstyle="italic")

    # ── InfoNCE: curved arrows between encoder means ──────────────────────────
    mid_x = X_ENC + BOX_W_ENC / 2 + 0.22
    _curved_arrow(ax, mid_x, Y_EHR, mid_x, Y_ECG, color=C_CONS, lw=1.0, rad=-0.6)
    _curved_arrow(ax, mid_x, Y_ECG, mid_x, Y_CXR, color=C_CONS, lw=1.0, rad=-0.6)
    _curved_arrow(ax, mid_x, Y_EHR, mid_x, Y_CXR, color=C_CONS, lw=1.0, rad=-0.8)
    ax.text(mid_x - 0.45, Y_POE, "$\\mathcal{L}_{\\mathrm{consist}}$",
            ha="center", va="center", fontsize=7, color=C_CONS)

    # ── Encoder → PoE arrows ─────────────────────────────────────────────────
    for y, c in [(Y_EHR, C_EHR), (Y_ECG, C_ECG), (Y_CXR, C_CXR)]:
        _arrow(ax, X_ENC + BOX_W_ENC / 2 + 0.55, y, X_POE - BOX_W_POE / 2 - 0.05, Y_POE,
               color=c, connectionstyle=f"arc3,rad={0.0 if abs(y - Y_POE) < 0.05 else 0.15 * (1 if y > Y_POE else -1)}")

    # ── PoE fusion box ────────────────────────────────────────────────────────
    _box(ax, X_POE, Y_POE, BOX_W_POE, 1.8, C_POE, "PoE\nFusion", bold=True)
    ax.text(X_POE, Y_POE - 0.55, "$\\prod_m \\mathcal{N}(\\mu_m,\\sigma_m^2)$",
            ha="center", va="center", fontsize=6, color=C_POE)

    # ── PoE → z ───────────────────────────────────────────────────────────────
    _arrow(ax, X_POE + BOX_W_POE / 2 + 0.05, Y_POE, X_Z - BOX_W_Z / 2 - 0.05, Y_Z, color=C_POE, lw=1.5)

    # ── Shared z box ──────────────────────────────────────────────────────────
    _box(ax, X_Z, Y_Z, BOX_W_Z, 0.60, C_Z, "z", sublabel="d=32", bold=True)

    # ── KL arrow (z → prior) ─────────────────────────────────────────────────
    ax.annotate(
        "", xy=(X_Z + 0.05, Y_Z + 0.80), xytext=(X_Z, Y_Z + 0.30),
        arrowprops=dict(arrowstyle="->", color=C_KL, lw=1.0,
                        connectionstyle="arc3,rad=0.4"),
    )
    ax.text(X_Z + 0.55, Y_Z + 0.75, "KL to $\\mathcal{N}(0,I)$",
            ha="left", va="center", fontsize=6.5, color=C_KL)

    # ── z → Decoder arrows ───────────────────────────────────────────────────
    for y, c in [(Y_EHR, C_EHR), (Y_ECG, C_ECG), (Y_CXR, C_CXR)]:
        _arrow(ax, X_Z + BOX_W_Z / 2 + 0.05, Y_Z, X_DEC - BOX_W_DEC / 2 - 0.05, y,
               color=C_DEC, connectionstyle=f"arc3,rad={0.0 if abs(y - Y_Z) < 0.05 else -0.12 * (1 if y > Y_Z else -1)}")

    # ── Decoder boxes ─────────────────────────────────────────────────────────
    _box(ax, X_DEC, Y_EHR, BOX_W_DEC, BOX_H, C_EHR, "EHR Decoder", "MLP + Sigmoid")
    _box(ax, X_DEC, Y_ECG, BOX_W_DEC, BOX_H, C_ECG, "ECG Decoder", "MLP + Tanh")
    _box(ax, X_DEC, Y_CXR, BOX_W_DEC, BOX_H, C_CXR, "CXR Decoder", "Bilinear upsample")

    # ── Label head ────────────────────────────────────────────────────────────
    _arrow(ax, X_Z + BOX_W_Z / 2 + 0.05, Y_Z, X_DEC - BOX_W_DEC / 2 - 0.05, 0.75,
           color="#888888", lw=1.0,
           connectionstyle="arc3,rad=-0.2")
    _box(ax, X_DEC, 0.75, BOX_W_DEC, 0.45, "#888888", "Label Head", "2-class CE")

    # ── Output labels ─────────────────────────────────────────────────────────
    for y, c, lbl in [(Y_EHR, C_EHR, "EHR′"), (Y_ECG, C_ECG, "ECG′"), (Y_CXR, C_CXR, "CXR′")]:
        ax.text(X_DEC + BOX_W_DEC / 2 + 0.15, y, lbl,
                ha="left", va="center", fontsize=7.5, color=c, fontstyle="italic")
    ax.text(X_DEC + BOX_W_DEC / 2 + 0.15, 0.75, "ŷ",
            ha="left", va="center", fontsize=7.5, color="#888888", fontstyle="italic")

    # ── Section labels ────────────────────────────────────────────────────────
    for x, lbl in [(X_ENC, "Encoders"), (X_POE, "PoE Fusion"), (X_Z, "Latent"), (X_DEC, "Decoders")]:
        ax.text(x, FIG_H - 0.25, lbl, ha="center", va="center",
                fontsize=7.5, color="#444444", fontstyle="italic",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

    plt.tight_layout(pad=0.3)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper", "figures")
    os.makedirs(out_dir, exist_ok=True)

    pdf_path = os.path.join(out_dir, "arch.pdf")
    png_path = os.path.join(out_dir, "arch.png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=200)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    print(f"Saved -> {pdf_path}")
    print(f"Saved -> {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
