"""Dynamic Time Warping distance between real and generated time series.

DTW measures temporal similarity allowing elastic alignment — better than MSE for
physiological signals where morphology matters more than exact timing.

For long sequences (e.g. PTB-XL at 1000 time steps) we use a Sakoe-Chiba band
to keep complexity O(L * W) instead of O(L^2).  We also subsample n_pairs << N
random pairs; exact coverage is not needed for a distributional metric.
"""

from __future__ import annotations

import numpy as np


def _dtw_distance(x: np.ndarray, y: np.ndarray, window: int | None = None) -> float:
    """DTW distance between two 1-D sequences with optional Sakoe-Chiba band."""
    n, m = len(x), len(y)
    if window is None:
        window = max(int(0.1 * max(n, m)), 1)   # 10% band by default

    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - window)
        j_hi = min(m, i + window) + 1
        for j in range(j_lo, j_hi):
            cost = abs(x[i - 1] - y[j - 1])
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    return float(dtw[n, m])


def dtw_score(
    real_ts: np.ndarray,
    fake_ts: np.ndarray,
    n_pairs: int = 200,
    max_len: int = 200,
    seed: int = 0,
) -> float:
    """Mean DTW between random real/fake pairs.

    Args:
        real_ts: [N_real, channels, length]
        fake_ts: [N_fake, channels, length]
        n_pairs: number of random pairs to average (DTW is expensive per pair)
        max_len: subsample sequences longer than this for speed
        seed:    RNG seed for reproducibility

    Returns:
        scalar: lower is better (fake TS are more similar to real TS)
    """
    n_real, C, L = real_ts.shape
    n_fake = fake_ts.shape[0]

    rng = np.random.default_rng(seed)
    real_idx = rng.integers(0, n_real, n_pairs)
    fake_idx = rng.integers(0, n_fake, n_pairs)

    # Subsample along time axis for long sequences
    if L > max_len:
        step = L // max_len
        real_ts = real_ts[:, :, ::step]
        fake_ts = fake_ts[:, :, ::step]
        L = real_ts.shape[-1]

    distances = []
    for ri, fi in zip(real_idx, fake_idx):
        d = 0.0
        for c in range(C):
            d += _dtw_distance(real_ts[ri, c], fake_ts[fi, c])
        distances.append(d / C / L)    # average over leads, normalise by length

    return float(np.mean(distances))
