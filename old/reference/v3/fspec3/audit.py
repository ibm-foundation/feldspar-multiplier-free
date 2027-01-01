"""Item C (spec v4.10 era, campaign 006): magnitude-structure audit.
Per weight matrix: are within-row chunk magnitudes distinguishable
from the isotropic null? Under isotropy the chunk squared-norm share
x of a unit row is Beta(2, (n-4)/2) ~ chi^2_4 / n; bin floor(log2 x)
and report KL(empirical || null) in bits/chunk, the tail ratio
(99.9th pct / median vs null), and top-1% mass vs null. Flag a class
for an extra magnitude bit when KL > 0.1. Runs in seconds; feeds the
tree race's per-class schedule (D13)."""
import numpy as np


def _null_cdf(t):
    # chi^2_4 cdf on n*x: F(t) = 1 - e^{-t/2}(1 + t/2)
    return 1.0 - np.exp(-t / 2.0) * (1.0 + t / 2.0)


def magnitude_audit(W):
    W = np.asarray(W, dtype=np.float64)
    n = W.shape[1]
    Wn = W / np.linalg.norm(W, axis=-1, keepdims=True)
    x = (Wn.reshape(W.shape[0], -1, 4) ** 2).sum(-1).ravel()
    x = x[x > 0]
    bins = np.floor(np.log2(x)).astype(int)
    lo, hi = bins.min(), bins.max()
    edges = np.arange(lo, hi + 2)
    Q = np.array([(bins == j).mean() for j in edges[:-1]])
    P = np.array([_null_cdf(2.0 ** (j + 1) * n) - _null_cdf(2.0 ** j * n)
                  for j in edges[:-1]])
    P = np.maximum(P, 1e-12)
    P = P / P.sum()
    m = Q > 0
    kl = float((Q[m] * np.log2(Q[m] / P[m])).sum())
    tail = float(np.quantile(x, 0.999) / np.median(x))
    # analytic null tail ratio via inverse cdf (coarse numeric invert)
    grid = np.linspace(1e-6, 60.0, 200000)
    cdf = _null_cdf(grid)
    null_med = grid[np.searchsorted(cdf, 0.5)] / n
    null_999 = grid[np.searchsorted(cdf, 0.999)] / n
    tail_vs_null = tail / (null_999 / null_med)
    top1 = float(np.sort(x)[-max(1, len(x) // 100):].sum() / x.sum())
    return kl, tail_vs_null, top1
