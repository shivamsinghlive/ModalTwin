"""Maximum Mean Discrepancy (MMD) for comparing EHR feature distributions.

MMD is a kernel two-sample test statistic: MMD^2 = 0 iff the two distributions
are identical.  We use the RBF (Gaussian) kernel with the median heuristic for
bandwidth selection, which is a standard choice for tabular/continuous features.

Reference: Gretton et al., "A Kernel Two-Sample Test", JMLR 2012.
"""

from __future__ import annotations

import numpy as np


def _rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    """RBF kernel matrix K(x_i, y_j) = exp(-gamma * ||x_i - y_j||^2)."""
    xx = np.sum(x ** 2, axis=1, keepdims=True)   # [N, 1]
    yy = np.sum(y ** 2, axis=1, keepdims=True)   # [M, 1]
    sq_dist = xx + yy.T - 2.0 * np.dot(x, y.T)  # [N, M]
    return np.exp(-gamma * np.clip(sq_dist, 0, None))


def mmd_score(
    real: np.ndarray,
    fake: np.ndarray,
    gamma: float | None = None,
    max_samples: int = 2000,
    seed: int = 0,
) -> float:
    """Unbiased MMD^2 between real and fake EHR feature distributions.

    Args:
        real: [N, D] real EHR features (numpy array)
        fake: [M, D] generated EHR features
        gamma: RBF bandwidth; if None uses the median heuristic
        max_samples: subsample if N or M exceeds this (O(N^2) memory)
        seed: RNG seed

    Returns:
        MMD^2 scalar (>= 0; smaller is better)
    """
    rng = np.random.default_rng(seed)

    if len(real) > max_samples:
        real = real[rng.choice(len(real), max_samples, replace=False)]
    if len(fake) > max_samples:
        fake = fake[rng.choice(len(fake), max_samples, replace=False)]

    real = real.astype(np.float64)
    fake = fake.astype(np.float64)

    if gamma is None:
        combined = np.concatenate([real, fake], axis=0)
        # pairwise squared distances for median heuristic (subsample for speed)
        n_sub = min(len(combined), 500)
        sub = combined[rng.choice(len(combined), n_sub, replace=False)]
        sq = np.sum((sub[:, None] - sub[None, :]) ** 2, axis=-1)
        median_sq = float(np.median(sq[sq > 0])) if (sq > 0).any() else 1.0
        gamma = 1.0 / (2.0 * median_sq + 1e-8)

    Kxx = _rbf_kernel(real, real, gamma)
    Kyy = _rbf_kernel(fake, fake, gamma)
    Kxy = _rbf_kernel(real, fake, gamma)

    n, m = len(real), len(fake)
    # Unbiased estimator: zero the diagonal for Kxx and Kyy
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    mmd2 = (
        Kxx.sum() / (n * (n - 1))
        + Kyy.sum() / (m * (m - 1))
        - 2.0 * Kxy.mean()
    )
    return float(max(mmd2, 0.0))
