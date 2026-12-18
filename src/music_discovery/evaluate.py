"""User-clustered bootstrap confidence intervals (pooled ratio-of-means & equal-weight per-user).

Events from the same user are correlated, and heavy users dominate event-pooled figures
(top 10% of users produce ~36% of listens in Yambda-50M). Always report equal-weight
per-user / paired within-user CIs alongside event-pooled CIs.
"""

from __future__ import annotations

import numpy as np


def user_ratio_ci(
    user_num: np.ndarray,
    user_den: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Event-pooled ratio-of-means sum(num) / sum(den) with user-clustered bootstrap CI."""
    num = np.asarray(user_num, dtype=np.float64)
    den = np.asarray(user_den, dtype=np.float64)
    mask = den > 0
    num, den = num[mask], den[mask]
    n = len(num)
    if n == 0 or den.sum() <= 0:
        return (float("nan"), float("nan"), float("nan"))

    point = float(num.sum() / den.sum())
    if n == 1:
        return (point, point, point)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        boots[start:stop] = num[idx].sum(axis=1) / den[idx].sum(axis=1)

    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1.0 - alpha / 2))
    return (point, lo, hi)


def user_mean_ci(
    values: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Equal-weight per-user mean with bootstrap 95% CI (ignores NaNs)."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = float(x.mean())
    if n == 1:
        return (point, point, point)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        boots[start:stop] = x[idx].mean(axis=1)

    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1.0 - alpha / 2))
    return (point, lo, hi)


def paired_user_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for mean(a - b) over users (ignoring pairs where either is NaN)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    return user_mean_ci(x[ok] - y[ok], n_boot=n_boot, seed=seed, alpha=alpha)


def ratio_of_ratios_ci(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """User-clustered bootstrap CI for (sum(num_a)/sum(den_a)) / (sum(num_b)/sum(den_b)).

    Arrays must be aligned by user (one entry per user in the union).
    """
    na = np.asarray(num_a, dtype=np.float64)
    da = np.asarray(den_a, dtype=np.float64)
    nb = np.asarray(num_b, dtype=np.float64)
    db = np.asarray(den_b, dtype=np.float64)
    mask = (da > 0) | (db > 0)
    na, da, nb, db = na[mask], da[mask], nb[mask], db[mask]
    n = len(na)
    if n == 0 or da.sum() <= 0 or db.sum() <= 0 or nb.sum() <= 0:
        return (float("nan"), float("nan"), float("nan"))

    point = float((na.sum() / da.sum()) / (nb.sum() / db.sum()))
    if n == 1:
        return (point, point, point)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        ra = na[idx].sum(axis=1) / np.maximum(da[idx].sum(axis=1), 1e-12)
        rb = nb[idx].sum(axis=1) / np.maximum(db[idx].sum(axis=1), 1e-12)
        boots[start:stop] = np.where(rb > 0, ra / rb, np.nan)

    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return (point, float("nan"), float("nan"))
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1.0 - alpha / 2))
    return (point, lo, hi)
