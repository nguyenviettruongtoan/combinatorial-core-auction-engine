from __future__ import annotations

import numpy as np
from scipy import stats


def summarize_with_ci(
    values: list[float] | np.ndarray,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.shape[0])
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1 or std == 0.0:
        return {"n": n, "mean": mean, "std": std, "ci_low": mean, "ci_high": mean}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    return {"n": n, "mean": mean, "std": std, "ci_low": ci_low, "ci_high": ci_high}


def paired_ttest(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> dict:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    diff = x - y
    if len(diff) < 2 or np.allclose(diff, diff[0]):
        return {"mean_diff": float(np.mean(diff)), "t_stat": 0.0, "p_value": 1.0}
    res = stats.ttest_rel(x, y)
    return {
        "mean_diff": float(np.mean(diff)),
        "t_stat": float(res.statistic),
        "p_value": float(res.pvalue),
    }
