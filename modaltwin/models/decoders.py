"""Per-modality decoders. Each maps the SHARED latent z back to a modality.

Because every decoder reads the same z, the generated modalities are coherent by
construction -- this is the structural cross-modal-consistency guarantee.

Architectures:
  EHR   — 3-layer MLP (tabular reconstruction)
  TS    — TCN-based decoder; mirrors the TCN encoder.  FC seeds an [B, hidden, 8]
          feature map, F.interpolate upsamples to ts_len, then 3 dilated causal
          conv blocks (dilation 1, 2, 4) refine the signal, and a pointwise
          Conv1d projects to ts_channels.  Raw output (no sigmoid); use MSE loss.
  Image — Multi-stage bilinear upsampling decoder.  FC seeds a [B, hidden, 4, 4]
          map; n_up = max(2, ceil(log2(max(img_size, 4) / 4))) Upsample+Conv+BN+ReLU
          stages double spatial resolution each time; a final F.interpolate corrects
          any residual size mismatch; Conv2d(ch, img_channels, 1) + Sigmoid finishes.
          Handles 32x32 (n_up=3: 4->8->16->32) and 224x224 (n_up=6: 4->...->256
          then interpolated to 224) correctly.
  Label — 2-layer MLP auxiliary head; returns logits.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────── shared TCN building block (decoder)

class _TCNDecBlock(nn.Module):
    """Dilated causal conv block with residual connection (decoder copy).

    Self-contained duplicate of the encoder's _TCNBlock so that decoders.py
    can be imported independently without pulling in encoders.py.
    """

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        # Left-pad so that output length equals input length (causal convolution).
        self._pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels, channels, kernel_size, padding=self._pad, dilation=dilation
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, C, L]
        # Trim the acausal tail introduced by left-padding.
        out = self.norm(F.relu(self.conv(x)[..., : x.size(-1)]))
        return x + out  # residual


# ─────────────────────────────────────────────────────── EHR decoder (MLP)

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


# ──────────────────────────────────────────────── TS decoder (TCN-based)

class TSDecoder(nn.Module):
    """TCN-based time-series decoder that mirrors the TCN encoder.

    Architecture:
      1. FC: z -> [B, hidden, 8]   (seed sequence of length 8)
      2. F.interpolate (linear)    [B, hidden, 8] -> [B, hidden, ts_len]
      3. Three _TCNDecBlock layers with dilation 1, 2, 4
      4. Conv1d(hidden, ts_channels, 1) -> [B, ts_channels, ts_len]

    No sigmoid — raw output intended for MSE loss.
    """

    _SEED_LEN: int = 8  # compressed seed length before interpolation

    def __init__(self, z_dim: int, ts_channels: int, ts_len: int, hidden: int):
        super().__init__()
        self.ts_len = ts_len
        self.ts_channels = ts_channels
        self.hidden = hidden

        # Step 1: project z to seed feature map
        self.fc = nn.Linear(z_dim, hidden * self._SEED_LEN)

        # Step 3: TCN refinement blocks (dilation 1, 2, 4)
        self.tcn = nn.Sequential(
            _TCNDecBlock(hidden, dilation=1),
            _TCNDecBlock(hidden, dilation=2),
            _TCNDecBlock(hidden, dilation=4),
        )

        # Step 4: pointwise projection to output channels
        self.out_proj = nn.Conv1d(hidden, ts_channels, kernel_size=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:  # z: [B, z_dim]
        B = z.size(0)

        # Step 1: FC -> reshape to [B, hidden, SEED_LEN]
        h = self.fc(z).view(B, self.hidden, self._SEED_LEN)

        # Step 2: upsample to target length
        h = F.interpolate(h, size=self.ts_len, mode='linear', align_corners=False)

        # Step 3: TCN refinement
        h = self.tcn(h)

        # Step 4: project to ts_channels
        return self.out_proj(h)  # [B, ts_channels, ts_len]


# ──────────────────────────────────────── Image decoder (multi-stage upsampling)

class ImageDecoder(nn.Module):
    """Multi-stage bilinear upsampling decoder.  Handles arbitrary img_size.

    Stage count:
      n_up = max(2, ceil(log2(max(img_size, 4) / 4)))

    Examples:
      img_size=32  -> n_up=3  -> 4->8->16->32            (exact)
      img_size=224 -> n_up=6  -> 4->8->16->32->64->128->256, interpolate to 224

    Each stage: Upsample(x2, bilinear) + Conv2d + BatchNorm2d + ReLU.
    Channels halve per stage with a floor of 16.
    Final: Conv2d(ch, img_channels, 1) + Sigmoid.
    """

    def __init__(self, z_dim: int, img_channels: int, img_size: int, hidden: int):
        super().__init__()
        self.img_size = img_size
        self.img_channels = img_channels

        # Number of x2 upsample stages
        self.n_up = max(2, math.ceil(math.log2(max(img_size, 4) / 4)))

        # FC: z -> [B, hidden, 4, 4]
        self.fc = nn.Linear(z_dim, hidden * 4 * 4)
        self.hidden = hidden

        # Build upsampling stages
        stages: list[nn.Module] = []
        in_ch = hidden
        for _ in range(self.n_up):
            out_ch = max(16, in_ch // 2)
            stages.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

        # Final 1x1 projection + activation
        self.final = nn.Sequential(
            nn.Conv2d(in_ch, img_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:  # z: [B, z_dim]
        B = z.size(0)

        # Seed feature map [B, hidden, 4, 4]
        h = self.fc(z).view(B, self.hidden, 4, 4)

        # Progressive upsampling
        for stage in self.stages:
            h = stage(h)

        # Correct any residual spatial mismatch (e.g. 256 -> 224)
        if h.shape[-1] != self.img_size or h.shape[-2] != self.img_size:
            h = F.interpolate(
                h, size=(self.img_size, self.img_size),
                mode='bilinear', align_corners=False,
            )

        return self.final(h)  # [B, img_channels, img_size, img_size] in [0, 1]


# ──────────────────────────────────────────────── Label decoder (MLP)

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
