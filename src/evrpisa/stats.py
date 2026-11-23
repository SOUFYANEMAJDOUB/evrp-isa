"""Statistical tools used to test the hypotheses."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats


def a12(x: Sequence[float], y: Sequence[float]) -> float:
    """Vargha-Delaney A12: probability that a value of x is larger than a value of y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([x, y]))
    r1 = r[: len(x)].sum()
    return float((r1 / len(x) - (len(x) + 1) / 2) / len(y))


def a12_label(a: float) -> str:
    d = abs(a - 0.5)
    return "negligible" if d < 0.06 else "small" if d < 0.14 else "medium" if d < 0.21 else "large"


def wilcoxon_paired(x, y, alternative="two-sided") -> Dict[str, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    if np.allclose(d, 0):
        return {"W": float("nan"), "p": 1.0, "n": len(d)}
    res = stats.wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
    return {"W": float(res.statistic), "p": float(res.pvalue), "n": int((d != 0).sum())}


def holm(pvals: List[float]) -> List[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def friedman(matrix: np.ndarray) -> Dict[str, float]:
    """matrix: N instances x k algorithms (lower is better)."""
    if matrix.shape[1] < 3:
        return {"chi2": float("nan"), "p": float("nan")}
    res = stats.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
    ranks = np.apply_along_axis(stats.rankdata, 1, matrix).mean(axis=0)
    return {"chi2": float(res.statistic), "p": float(res.pvalue), "mean_ranks": ranks.tolist()}


def corrected_resampled_ttest(diff: np.ndarray, n_train: int, n_test: int) -> Dict[str, float]:
    """Nadeau & Bengio (2003) corrected t-test for repeated k-fold CV score differences."""
    diff = np.asarray(diff, float)
    J = len(diff)
    mean = diff.mean()
    var = diff.var(ddof=1)
    if var <= 0:
        return {"mean": float(mean), "t": float("inf") if mean > 0 else 0.0, "p": 0.0 if mean > 0 else 1.0}
    t = mean / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 1 - stats.t.cdf(t, df=J - 1)                    # one-sided: diff > 0
    return {"mean": float(mean), "t": float(t), "p": float(p)}


def bootstrap_ci(x, fn=np.mean, B=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    vals = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def energy_distance_test(A: np.ndarray, B: np.ndarray, n_perm: int = 999, seed: int = 0) -> Dict[str, float]:
    """Permutation two-sample test (energy statistic, Szekely & Rizzo 2004)."""
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(seed)
    Zall = np.vstack([A, B])
    n = len(A)
    D = cdist(Zall, Zall)

    def stat(idx_a, idx_b):
        return 2 * D[np.ix_(idx_a, idx_b)].mean() - D[np.ix_(idx_a, idx_a)].mean() - D[np.ix_(idx_b, idx_b)].mean()

    ia, ib = np.arange(n), np.arange(n, len(Zall))
    obs = stat(ia, ib)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(len(Zall))
        if stat(p[:n], p[n:]) >= obs:
            cnt += 1
    return {"E": float(obs), "p": float((cnt + 1) / (n_perm + 1))}
