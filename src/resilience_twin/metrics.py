"""Risk measures, utility metrics, paired bootstrap inference and inequality tools."""
from __future__ import annotations

from typing import Callable

import numpy as np


def cvar_upper(values: np.ndarray, alpha: float = 0.95, axis: int = -1) -> np.ndarray:
    """Rockafellar-Uryasev CVaR of loss at confidence level ``alpha`` (higher loss is worse).

    CVaR_alpha(L) = min_eta { eta + E[(L - eta)+] / (1 - alpha) } equals the expected loss in the
    worst ``(1 - alpha)`` tail of the distribution. Evaluated exactly on empirical order statistics
    with linear boundary interpolation when ``(1 - alpha) * n`` is non-integer:
      Let s = (1-alpha)*n, k = floor(s), r = s - k.
      CVaR = (sum of largest k values + r * (k+1)-th largest value) / s.
    This guarantees coherence properties: monotonicity in alpha, translation equivariance,
    positive homogeneity, and CVaR_alpha >= E[X].
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    x = np.asarray(values, dtype=float)
    if x.shape[axis] < 1:
        raise ValueError("values must be non-empty along axis")
    sorted_x = np.sort(x, axis=axis)
    n = sorted_x.shape[axis]
    s = (1.0 - alpha) * n
    nearest = round(s)
    if abs(s - nearest) < 1e-9:
        s = float(nearest)
    k_full = min(int(np.floor(s)), n)
    frac = s - k_full
    idx_full = np.arange(n - k_full, n)
    tail_sum = np.sum(np.take(sorted_x, idx_full, axis=axis), axis=axis)
    # Boundary term index n - k_full - 1 (clipped at 0 when k_full == n and frac == 0).
    b_idx = max(n - k_full - 1, 0)
    boundary_val = np.take(sorted_x, np.array([b_idx]), axis=axis).squeeze(axis=axis)
    total_mass = max(s, 1e-12)
    return (tail_sum + frac * boundary_val) / total_mass


def cvar_lower(values: np.ndarray, alpha: float = 0.05, axis: int = -1) -> np.ndarray:
    """Lower-tail expected shortfall of gains for the worst tail fraction ``alpha`` (default worst 5%)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    return -cvar_upper(-np.asarray(values, dtype=float), alpha=1.0 - alpha, axis=axis)


def gini(x: np.ndarray) -> float:
    v = np.asarray(x, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0.0
    # Shift to non-negative for inequality diagnostics of non-negative quantities.
    if np.any(v < 0):
        v = v - np.min(v)
    if np.allclose(v, 0):
        return 0.0
    s = np.sort(v)
    n = len(s)
    return float((2.0 * np.sum(np.arange(1, n + 1) * s) / (n * np.sum(s))) - (n + 1) / n)


def paired_bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n_boot: int = 400,
    confidence: float = 0.95,
    seed: int = 12345,
) -> dict[str, float]:
    """Paired nonparametric bootstrap for comparing two policies on common random numbers."""
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    if x_arr.shape != y_arr.shape:
        raise ValueError("Paired bootstrap requires matching sample shapes")
    stat_fn = statistic or (lambda a, b: float(np.mean(a - b)))
    point = float(stat_fn(x_arr, y_arr))
    rng = np.random.default_rng(seed)
    n = len(x_arr)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = stat_fn(x_arr[idx], y_arr[idx])
    lo = float(np.quantile(boots, (1 - confidence) / 2))
    hi = float(np.quantile(boots, 1 - (1 - confidence) / 2))
    return {"estimate": point, "ci_low": lo, "ci_high": hi, "std_error": float(np.std(boots, ddof=1))}


def probability_ci(k: int | np.ndarray, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    from scipy.stats import norm

    z = float(norm.ppf(1 - alpha / 2))
    phat = float(k) / max(n, 1)
    denom = 1.0 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    if abs(lo) < 1e-14:
        lo = 0.0
    if abs(hi - 1.0) < 1e-14:
        hi = 1.0
    return lo, hi


def expected_shortfall_ratio(losses: np.ndarray, alpha: float = 0.95) -> float:
    return float(cvar_upper(np.asarray(losses, dtype=float), alpha=alpha))
