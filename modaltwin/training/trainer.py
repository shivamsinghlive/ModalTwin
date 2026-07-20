"""Training loop with beta-VAE annealing and cosine LR scheduling."""

from __future__ import annotations

import os

import torch
from torch.utils.data import DataLoader

from ..data.base import collate
from .loss import elbo_loss, sample_drop_mask


def _to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if k == "mask":
            out[k] = {m: t.to(device) for m, t in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


class Trainer:
    def __init__(self, model, train_ds, val_ds, cfg: dict, device="cpu"):
        self.model = model.to(device)
        self.device = device
        self.cfg = cfg
        self.train_loader = DataLoader(
            train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate
        )
        self.opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

        # Cosine LR annealing (optional)
        schedule = cfg.get("lr_schedule", "none")
        if schedule == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.01
            )
        else:
            self.scheduler = None

    def _get_beta(self, epoch: int) -> float:
        """Linear beta-VAE annealing from 0 → kl_weight over beta_anneal_epochs."""
        anneal = self.cfg.get("beta_anneal_epochs", 0)
        if anneal <= 0:
            return self.cfg["kl_weight"]
        return min(epoch / anneal, 1.0) * self.cfg["kl_weight"]

    def _run_epoch(self, loader, train: bool, epoch: int = 0):
        self.model.train(train)
        agg, n = {}, 0
        beta = self._get_beta(epoch)  # same annealing schedule for train and val
        torch.set_grad_enabled(train)
        for batch in loader:
            batch = _to_device(batch, self.device)
            drop = sample_drop_mask(batch["mask"], self.cfg["modality_dropout"]) if train else None
            out = self.model(batch, drop_mask=drop)
            loss, comps = elbo_loss(out, batch, self.cfg, beta=beta)
            if train:
                if not torch.isfinite(loss):
                    print(f"  [WARN] non-finite loss ({loss.item():.4f}) at epoch {epoch}, batch skipped")
                    continue
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.opt.step()
            bs = batch["ehr"].shape[0]
            n += bs
            for k, v in comps.items():
                agg[k] = agg.get(k, 0.0) + v * bs
        torch.set_grad_enabled(True)
        return {k: v / max(n, 1) for k, v in agg.items()}

    def fit(self, reporter=None):
        for epoch in range(1, self.cfg["epochs"] + 1):
            tr = self._run_epoch(self.train_loader, train=True, epoch=epoch)
            va = self._run_epoch(self.val_loader, train=False, epoch=epoch)
            if self.scheduler is not None:
                self.scheduler.step()
            if reporter:
                reporter.log_epoch(epoch, tr, va)
            if epoch % self.cfg["log_every"] == 0:
                print(
                    f"epoch {epoch:3d} | β={tr.get('beta', self.cfg['kl_weight']):.3f} "
                    f"| train {tr['total']:.4f} "
                    f"(ehr {tr['ehr']:.3f} ts {tr['ts']:.3f} "
                    f"img {tr['img']:.3f} kl {tr['kl']:.3f} "
                    f"cons {tr.get('consistency', 0):.3f}) "
                    f"| val {va['total']:.4f}"
                )
        self.save(self.cfg["ckpt_path"])
        return self

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"model": self.model.state_dict(), "cfg": self.cfg}, path)
        print(f"saved checkpoint -> {path}")
