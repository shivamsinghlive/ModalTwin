"""Per-modality decoders. Each maps the SHARED latent z back to a modality.

Because every decoder reads the same z, the generated modalities are coherent by
construction -- this is the structural cross-modal-consistency guarantee.

The image decoder is a plain VAE decoder (CPU-friendly, somewhat blurry). The
intended upgrade for high-fidelity X-rays is a latent-diffusion decoder
conditioned on z; the interface (z -> image) stays identical.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EHRDecoder(nn.Module):
    def __init__(self, z_dim: int, ehr_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, ehr_dim),
        )

    def forward(self, z):
        return self.net(z)  # [B, ehr_dim]


class TSDecoder(nn.Module):
    def __init__(self, z_dim: int, ts_channels: int, ts_len: int, hidden: int):
        super().__init__()
        self.ts_len = ts_len
        self.ts_channels = ts_channels
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, ts_channels * ts_len),
        )

    def forward(self, z):
        out = self.net(z)
        return out.view(-1, self.ts_channels, self.ts_len)  # [B, C, L]


class ImageDecoder(nn.Module):
    def __init__(self, z_dim: int, img_channels: int, img_size: int, hidden: int):
        super().__init__()
        self.img_size = img_size
        self.img_channels = img_channels
        # start from a 4x4 feature map and upsample to img_size
        self.base = img_size // 4
        self.fc = nn.Linear(z_dim, 32 * self.base * self.base)
        self.deconv = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),   # x2
            nn.ConvTranspose2d(16, img_channels, 4, stride=2, padding=1),    # x2
            nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 32, self.base, self.base)
        return self.deconv(h)  # [B, C, H, W] in [0,1]


class LabelDecoder(nn.Module):
    """Auxiliary head p(y | z). Lets prior-sampled twins carry a label so that
    unconditional TSTR (train downstream on synthetic) is possible."""

    def __init__(self, z_dim: int, n_classes: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, z):
        return self.net(z)  # logits [B, n_classes]
