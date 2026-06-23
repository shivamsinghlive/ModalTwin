"""The ModalTwin model: a partial-observability multimodal PoE-VAE.

Forward flow
------------
1. Encode each PRESENT (and not modality-dropped) modality -> Gaussian expert.
2. Aggregate experts via Product-of-Experts -> single patient posterior q(z|.).
3. Sample z (reparameterisation).
4. Decode ALL modalities (+ label) from the shared z.

Key methods
-----------
- forward(batch, drop_mask)   : training forward, returns posterior + recons.
- encode(batch, encode_mask)  : posterior from an arbitrary present subset.
- generate(n)                 : sample z ~ prior, decode complete twins (+labels).
- impute(batch)               : complete missing modalities from observed ones.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..data.base import MODALITIES
from .decoders import EHRDecoder, ImageDecoder, LabelDecoder, TSDecoder
from .encoders import EHREncoder, ImageEncoder, TSEncoder
from .poe import product_of_experts


class ModalTwin(nn.Module):
    def __init__(self, data_cfg: dict, model_cfg: dict):
        super().__init__()
        z = model_cfg["z_dim"]
        h = model_cfg["hidden"]
        self.z_dim = z
        self.use_label_head = model_cfg.get("use_label_head", True)

        self.encoders = nn.ModuleDict({
            "ehr": EHREncoder(data_cfg["ehr_dim"], z, h),
            "ts": TSEncoder(data_cfg["ts_channels"], data_cfg["ts_len"], z, h),
            "img": ImageEncoder(data_cfg["img_channels"], data_cfg["img_size"], z, h),
        })
        self.decoders = nn.ModuleDict({
            "ehr": EHRDecoder(z, data_cfg["ehr_dim"], h),
            "ts": TSDecoder(z, data_cfg["ts_channels"], data_cfg["ts_len"], h),
            "img": ImageDecoder(z, data_cfg["img_channels"], data_cfg["img_size"], h),
        })
        if self.use_label_head:
            self.label_decoder = LabelDecoder(z, model_cfg["n_classes"], h)

    # ------------------------------------------------------------------ encode
    def _modal_posteriors(self, batch: dict) -> tuple[dict, dict]:
        """Run each encoder independently. Returns (modal_mu, modal_logvar) dicts."""
        modal_mu, modal_logvar = {}, {}
        for m in MODALITIES:
            modal_mu[m], modal_logvar[m] = self.encoders[m](batch[m])
        return modal_mu, modal_logvar

    def encode(self, batch: dict, encode_mask: dict[str, torch.Tensor]):
        """Aggregate experts over the modalities flagged True in `encode_mask`.

        encode_mask[m] : bool tensor [B]. Returns (mu, logvar), each [B, z].
        """
        modal_mu, modal_logvar = self._modal_posteriors(batch)
        mus = torch.stack([modal_mu[m] for m in MODALITIES], dim=0)       # [M, B, z]
        logvars = torch.stack([modal_logvar[m] for m in MODALITIES], dim=0)
        present = torch.stack([encode_mask[m].float() for m in MODALITIES], dim=0)
        return product_of_experts(mus, logvars, present)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    # ------------------------------------------------------------------ decode
    def decode(self, z: torch.Tensor) -> dict:
        out = {m: self.decoders[m](z) for m in MODALITIES}
        if self.use_label_head:
            out["label"] = self.label_decoder(z)
        return out

    # ----------------------------------------------------------------- forward
    def forward(self, batch: dict, drop_mask: dict[str, torch.Tensor] | None = None):
        """Training forward.

        `drop_mask[m]` True means modality m is REMOVED from the encoding subset
        for this step (even if present), forcing the model to reconstruct it from
        the other modalities -> cross-modal imputation training.

        Returns `modal_mu`: per-modality encoder means (before PoE), used by the
        contrastive consistency loss to enforce cross-modal agreement.
        """
        present = batch["mask"]
        if drop_mask is None:
            encode_mask = present
        else:
            encode_mask = {m: present[m] & ~drop_mask[m] for m in MODALITIES}

        # Encode each modality independently (always, regardless of mask).
        # Reuses the same helper as encode() — no duplicate encoder calls.
        modal_mu, modal_logvar = self._modal_posteriors(batch)

        # PoE aggregation over the encode_mask subset -> shared patient posterior
        mus = torch.stack([modal_mu[m] for m in MODALITIES], dim=0)
        logvars = torch.stack([modal_logvar[m] for m in MODALITIES], dim=0)
        flags = torch.stack([encode_mask[m].float() for m in MODALITIES], dim=0)
        mu, logvar = product_of_experts(mus, logvars, flags)

        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return {
            "mu": mu, "logvar": logvar, "z": z, "recon": recon,
            "encode_mask": encode_mask, "modal_mu": modal_mu,
        }

    # -------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, n: int, device="cpu") -> dict:
        """Sample z ~ N(0, I) and decode complete twins. Returns decoded modalities;
        if a label head exists, also returns predicted `label`."""
        z = torch.randn(n, self.z_dim, device=device)
        out = self.decode(z)
        if self.use_label_head:
            out["label"] = out["label"].argmax(dim=-1)
        out["z"] = z
        return out

    @torch.no_grad()
    def impute(self, batch: dict) -> dict:
        """Complete missing modalities from the observed ones (uses posterior mean)."""
        mu, _ = self.encode(batch, batch["mask"])
        return self.decode(mu)
