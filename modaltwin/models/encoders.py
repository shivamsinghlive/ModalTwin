"""Per-modality encoders. Each maps a modality input to (mu, logvar) of z.

Deliberately small so everything runs on CPU. Swap these for transformers /
ResNets / temporal models when moving to real data and GPUs -- the rest of the
framework is agnostic to the encoder internals.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EHREncoder(nn.Module):
    def __init__(self, ehr_dim: int, z_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ehr_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head = nn.Linear(hidden, 2 * z_dim)
        self.z_dim = z_dim

    def forward(self, x):  # x: [B, ehr_dim]
        h = self.net(x)
        mu, logvar = self.head(h).chunk(2, dim=-1)
        return mu, logvar


class TSEncoder(nn.Module):
    def __init__(self, ts_channels: int, ts_len: int, z_dim: int, hidden: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(ts_channels, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 8, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * z_dim),
        )
        self.z_dim = z_dim

    def forward(self, x):  # x: [B, C, L]
        mu, logvar = self.head(self.conv(x)).chunk(2, dim=-1)
        return mu, logvar


class ImageEncoder(nn.Module):
    def __init__(self, img_channels: int, img_size: int, z_dim: int, hidden: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(img_channels, 16, 3, stride=2, padding=1), nn.ReLU(),   # H/2
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),             # H/4
            nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 4 * 4, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * z_dim),
        )
        self.z_dim = z_dim

    def forward(self, x):  # x: [B, C, H, W]
        mu, logvar = self.head(self.conv(x)).chunk(2, dim=-1)
        return mu, logvar
