"""Per-modality encoders. Each maps a modality input to (mu, logvar) of z.

Architectures:
  EHR   — 3-layer MLP (handles tabular features up to ~100-dim)
  TS    — TCN (Temporal Convolutional Network) with dilated causal convolutions;
          handles variable-length signals (12-lead ECG, vitals, etc.)
  Image — ResNet-18 backbone with adapted first conv for arbitrary channel count;
          falls back to a lightweight CNN if torchvision is unavailable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ───────────────────────────────────────────── EHR encoder (MLP)

class EHREncoder(nn.Module):
    def __init__(self, ehr_dim: int, z_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ehr_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
        )
        self.head = nn.Linear(hidden // 2, 2 * z_dim)
        self.z_dim = z_dim

    def forward(self, x):   # x: [B, ehr_dim]
        mu, logvar = self.head(self.net(x)).chunk(2, dim=-1)
        return mu, logvar


# ───────────────────────────────────────────── TCN encoder (time series)

class _TCNBlock(nn.Module):
    """Dilated causal conv block with residual connection."""
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        # left-pad so output length = input length (causal)
        self._pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels, channels, kernel_size, padding=self._pad, dilation=dilation
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):   # x: [B, C, L]
        out = self.norm(F.relu(self.conv(x)[..., : x.size(-1)]))  # trim acausal tail
        return x + out      # residual


class TSEncoder(nn.Module):
    """TCN encoder for physiological time series (ECG, vitals, etc.).

    4 TCN blocks with exponentially increasing dilation (1, 2, 4, 8) give a
    receptive field of ~30 time steps per block-group, sufficient for typical
    ECG morphology features.  Global average pooling collapses the time axis.
    """
    def __init__(self, ts_channels: int, ts_len: int, z_dim: int, hidden: int):
        super().__init__()
        self.input_proj = nn.Conv1d(ts_channels, hidden, kernel_size=1)
        self.tcn = nn.Sequential(
            _TCNBlock(hidden, dilation=1),
            _TCNBlock(hidden, dilation=2),
            _TCNBlock(hidden, dilation=4),
            _TCNBlock(hidden, dilation=8),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(hidden, 2 * z_dim)
        self.z_dim = z_dim

    def forward(self, x):   # x: [B, ts_channels, ts_len]
        h = F.relu(self.input_proj(x))
        h = self.tcn(h)
        h = self.pool(h).squeeze(-1)    # [B, hidden]
        mu, logvar = self.head(h).chunk(2, dim=-1)
        return mu, logvar


# ───────────────────────────────────────────── Image encoder (ResNet-18)

def _make_resnet_encoder(img_channels: int, img_size: int, z_dim: int):
    """Build a ResNet-18 backbone adapted for arbitrary channel count and image size."""
    import torchvision.models as tvm
    backbone = tvm.resnet18(weights=None)

    # Adapt the first conv for non-RGB inputs (e.g. 1-channel chest X-ray)
    first_conv = nn.Conv2d(img_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    backbone.conv1 = first_conv

    # For small images (< 64 px) reduce stride and drop the max-pool so we don't
    # throw away spatial information before layer1 even starts.
    if img_size < 64:
        backbone.conv1 = nn.Conv2d(img_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()

    # Strip the final FC layer; keep everything up to the AdaptiveAvgPool
    backbone.fc = nn.Identity()
    return backbone     # output: [B, 512]


class _LightweightCNNEncoder(nn.Module):
    """Fallback image encoder when torchvision is not available."""
    def __init__(self, img_channels: int, img_size: int, z_dim: int, hidden: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(img_channels, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * z_dim),
        )

    def forward(self, x):
        return self.head(self.conv(x)).chunk(2, dim=-1)


class ImageEncoder(nn.Module):
    """ResNet-18 image encoder (falls back to lightweight CNN without torchvision)."""
    def __init__(self, img_channels: int, img_size: int, z_dim: int, hidden: int):
        super().__init__()
        self.z_dim = z_dim
        try:
            self.backbone = _make_resnet_encoder(img_channels, img_size, z_dim)
            self.head = nn.Linear(512, 2 * z_dim)
            self._use_resnet = True
        except ImportError:
            self.backbone = _LightweightCNNEncoder(img_channels, img_size, z_dim, hidden)
            self.head = None
            self._use_resnet = False

    def forward(self, x):   # x: [B, C, H, W]
        if self._use_resnet:
            h = self.backbone(x)            # [B, 512]
            if h.dim() > 2:
                h = h.flatten(1)
            mu, logvar = self.head(h).chunk(2, dim=-1)
        else:
            mu, logvar = self.backbone(x)
        return mu, logvar
