"""Independent per-modality VAE baseline.

Trains THREE separate single-modality VAEs with NO shared patient latent.
When twins are generated each VAE samples independently, so there is no
cross-modal coupling.  Cross-modal consistency gap should be ≈ 0, proving that
the shared-z in ModalTwin is the cause of coherence.

Usage:
    python scripts/train_baseline.py --config configs/default.yaml
    python scripts/train_baseline.py --config configs/default.yaml --n 2000

Outputs (saved alongside ModalTwin results for direct comparison):
    checkpoints/baseline_ehr.pt
    checkpoints/baseline_ts.pt
    checkpoints/baseline_img.pt
    results/baseline_<timestamp>/metrics.json   (consistency + TSTR)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# allow running from repo root without installing the package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modaltwin.data.base import MODALITIES, collate
from modaltwin.data.synthetic import make_synthetic
from modaltwin.eval.consistency import cross_modal_consistency_real
from modaltwin.eval.tstr import tstr_score
from modaltwin.eval.dtw import dtw_score
from modaltwin.eval.mmd import mmd_score
from modaltwin.utils import load_config, set_seed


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


# ─────────────────────────────────────────── Minimal single-modality VAE

class _SingleVAE(nn.Module):
    """One VAE per modality.  No shared latent with any other modality."""

    def __init__(self, input_dim: int, z_dim: int, hidden: int, output_kind: str = "mse"):
        super().__init__()
        self.z_dim = z_dim
        self.output_kind = output_kind  # "mse" or "bce"

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, z_dim)
        self.logvar_head = nn.Linear(hidden, z_dim)

        self.decoder = nn.Sequential(
            nn.Linear(z_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )
        if output_kind == "bce":
            self.decoder.add_module("sigmoid", nn.Sigmoid())

    def encode(self, x):
        h = self.encoder(x.flatten(1))
        return self.mu_head(h), self.logvar_head(h)

    def decode(self, z, shape):
        out = self.decoder(z)
        return out.view(-1, *shape)

    def forward(self, x):
        flat_shape = x.shape[1:]
        mu, logvar = self.encode(x)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        recon = self.decode(z, flat_shape)
        return recon, mu, logvar

    @torch.no_grad()
    def generate(self, n: int, shape, device="cpu"):
        z = torch.randn(n, self.z_dim, device=device)
        return self.decode(z, shape)


def _vae_loss(recon, target, mu, logvar, kind: str, kl_weight: float):
    if kind == "mse":
        recon_loss = F.mse_loss(recon, target)
    else:
        recon_loss = F.binary_cross_entropy(recon, target)
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
    return recon_loss + kl_weight * kl


def _train_vae(vae, loader, modality: str, cfg: dict, device: str):
    opt = torch.optim.Adam(vae.parameters(), lr=cfg["lr"])
    kl_w = cfg["kl_weight"]
    for epoch in range(1, cfg["epochs"] + 1):
        vae.train()
        total = 0.0
        for batch in loader:
            x = batch[modality].to(device)
            mask = batch["mask"][modality].to(device)
            if mask.sum() == 0:
                continue
            x = x[mask]
            recon, mu, logvar = vae(x)
            loss = _vae_loss(recon, x, mu, logvar, vae.output_kind, kl_w)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()
            total += loss.item()
        if epoch % cfg.get("log_every", 5) == 0:
            print(f"  [{modality}] epoch {epoch:3d} | loss {total / len(loader):.4f}")


# ─────────────────────────────────────────── Wrapper to look like ModalTwin

class IndependentBaseline(nn.Module):
    """Wraps 3 independent VAEs to match the ModalTwin generate/encode interface."""

    def __init__(self, vaes: dict, shapes: dict):
        super().__init__()
        self.vaes = nn.ModuleDict(vaes)
        self.shapes = shapes          # {modality: original_shape}
        self.z_dim = vaes["ehr"].z_dim

    @torch.no_grad()
    def generate(self, n: int, device="cpu") -> dict:
        out = {}
        for m in MODALITIES:
            shape = self.shapes[m]
            out[m] = self.vaes[m].generate(n, shape, device=device)
        # fake label via EHR z mean (closest thing to a label head)
        out["label"] = torch.zeros(n, dtype=torch.long, device=device)
        out["z"] = torch.randn(n, self.z_dim, device=device)
        return out

    # Needed by cross_modal_consistency
    @property
    def encoders(self):
        class _FakeEncoders:
            def __init__(self, vaes):
                self._vaes = vaes

            def __getitem__(self, m):
                vae = self._vaes[m]

                class _Enc(nn.Module):
                    def __init__(self, v):
                        super().__init__()
                        self._v = v

                    def forward(self, x):
                        return self._v.encode(x)

                return _Enc(vae)

        return _FakeEncoders(self.vaes)

    def encode(self, batch: dict, encode_mask: dict) -> tuple:
        """Return the active modality's VAE posterior.

        Each independent VAE has its own separate latent space.  Cross-modal
        cosine similarities (E1-real) will be ≈0 because z_ehr and z_ecg come
        from different randomly-initialised spaces — not a shared patient latent.
        """
        B, device = batch["ehr"].shape[0], batch["ehr"].device
        for m in MODALITIES:
            flags = encode_mask[m]
            if isinstance(flags, torch.Tensor) and flags.any():
                mu, lv = self.vaes[m].encode(batch[m].to(device))
                return mu, lv
        return (torch.zeros(B, self.z_dim, device=device),
                torch.zeros(B, self.z_dim, device=device))

    @torch.no_grad()
    def impute(self, batch: dict) -> dict:
        """Self-reconstruction only — no cross-modal imputation without shared z."""
        device = next(self.parameters()).device
        out = {}
        for m in MODALITIES:
            x = batch[m].to(device)
            mu, _ = self.vaes[m].encode(x)
            out[m] = self.vaes[m].decode(mu, self.shapes[m])
        return out

    def eval(self):
        super().eval()
        for v in self.vaes.values():
            v.eval()
        return self


# ─────────────────────────────────────────── Main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--n", type=int, default=None, help="twins to generate for eval")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = cfg.get("device", "cpu")

    source = cfg["data"]["source"]
    if source not in LOADERS:
        raise NotImplementedError(
            f"data.source='{source}' not supported. Available: {list(LOADERS.keys())}"
        )

    train_ds, val_ds = LOADERS[source](cfg["data"], cfg["seed"])
    loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                        shuffle=True, collate_fn=collate)

    dc = cfg["data"]
    shapes = {
        "ehr": (dc["ehr_dim"],),
        "ts":  (dc["ts_channels"], dc["ts_len"]),
        "img": (dc["img_channels"], dc["img_size"], dc["img_size"]),
    }
    dims = {
        "ehr": dc["ehr_dim"],
        "ts":  dc["ts_channels"] * dc["ts_len"],
        "img": dc["img_channels"] * dc["img_size"] * dc["img_size"],
    }
    kinds = {"ehr": "mse", "ts": "mse", "img": "bce"}

    train_cfg = cfg["train"]
    z = cfg["model"]["z_dim"]
    h = cfg["model"]["hidden"]

    vaes = {}
    os.makedirs("checkpoints", exist_ok=True)
    for m in MODALITIES:
        print(f"\n── Training independent VAE for [{m}] ──")
        vae = _SingleVAE(dims[m], z, h, kinds[m]).to(device)
        _train_vae(vae, loader, m, train_cfg, device)
        path = f"checkpoints/baseline_{m}.pt"
        torch.save(vae.state_dict(), path)
        print(f"  saved -> {path}")
        vaes[m] = vae

    baseline = IndependentBaseline(vaes, shapes)
    baseline.eval()

    n_eval = args.n or cfg["eval"].get("n_generate", 1000)
    print(f"\n── Evaluating baseline (n={n_eval}) ──")
    # Use real-data single-modal metric; gap ≈ 0 expected (no shared latent)
    cons = cross_modal_consistency_real(baseline, val_ds, n=500, device=device)
    print(f"  consistency_real | coherent {cons['coherent']:.4f} | "
          f"shuffled {cons['shuffled']:.4f} | gap {cons['gap']:.4f}")
    print("  (gap ≈ 0 expected — independent z spaces share no patient information)")

    print("\n── TSTR downstream utility (EHR feature) ──")
    tstr_ehr = tstr_score(baseline, train_ds, val_ds, feature="ehr", device=device)
    for k, v in tstr_ehr.items():
        print(f"  {k:14s}: {v:.4f}")

    print("\n── Per-modality fidelity ──")
    import numpy as np
    twins_eval = baseline.generate(min(500, n_eval), device=device)
    real_ts  = np.stack([val_ds[i]["ts"].numpy()  for i in range(len(val_ds))])
    real_ehr = np.stack([val_ds[i]["ehr"].numpy() for i in range(len(val_ds))])
    dtw = dtw_score(real_ts, twins_eval["ts"].cpu().numpy(), n_pairs=100)
    mmd = mmd_score(real_ehr, twins_eval["ehr"].cpu().numpy())
    print(f"  DTW (TS)  : {dtw:.6f}")
    print(f"  MMD² (EHR): {mmd:.6f}")

    # Save results
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = f"results/baseline_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    import json
    metrics = {"consistency_real": cons, "tstr_ehr": tstr_ehr, "dtw": dtw, "mmd": mmd}
    with open(f"{out_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  metrics saved -> {out_dir}/metrics.json")
    print("\nCompare these metrics against ModalTwin to confirm shared-z causes coherence.")


if __name__ == "__main__":
    main()
