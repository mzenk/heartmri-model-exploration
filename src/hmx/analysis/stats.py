"""Small statistics helpers for the report: case-level bootstrap CIs and Bland-Altman agreement."""

from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile CI of the mean over independent units (pass one value per case)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mean_ci(df: pd.DataFrame, by: list[str], value: str, unit: str = "case_id", **kw) -> pd.DataFrame:
    """Mean and bootstrap CI of `value` per group, after averaging within `unit` (e.g. over phases/seeds)."""
    per_unit = df.groupby([*by, unit], observed=True, dropna=False)[value].mean().reset_index()
    rows = []
    for key, g in per_unit.groupby(by, observed=True, dropna=False):
        lo, hi = bootstrap_ci(g[value].to_numpy(), **kw)
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True)),
                     "mean": g[value].mean(), "lo": lo, "hi": hi, "n": g[value].notna().sum()})  # fmt: skip
    return pd.DataFrame(rows)


def bland_altman(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Bias (mean pred - gt) and 95% limits of agreement."""
    d = np.asarray(pred, float) - np.asarray(gt, float)
    d = d[~np.isnan(d)]
    sd = d.std(ddof=1)
    return {
        "bias": d.mean(),
        "sd": sd,
        "loa_lo": d.mean() - 1.96 * sd,
        "loa_hi": d.mean() + 1.96 * sd,
        "n": len(d),
    }
