"""Paired statistical tests shared by result-processing scripts."""
import numpy as np
from scipy import stats


def paired_effects(a, b) -> tuple[int, float, float]:
    """Nonzero count, median paired difference and signed rank-biserial r."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired samples must be equal-length vectors")
    if not len(a):
        return 0, float("nan"), float("nan")
    diff = a - b
    nonzero = diff[diff != 0]
    if not len(nonzero):
        return 0, float(np.median(diff)), 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    r = (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()
    return len(nonzero), float(np.median(diff)), float(r)


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test. Returns (statistic, p).

    If every paired difference is zero, SciPy cannot run the test; the two
    methods are identical, so p = 1.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same length")
    if np.all(a - b == 0):
        return 0.0, 1.0
    # zero differences are dropped
    res = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def holm_correct(pvalues) -> np.ndarray:
    """Holm (step-down) adjusted p-values, in the original order."""
    p = np.asarray(pvalues, dtype=float)
    if np.isnan(p).any():
        raise ValueError("p-values contain NaN")
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    scaled = (m - np.arange(m)) * p[order]          # m, m-1, ..., 1
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted


