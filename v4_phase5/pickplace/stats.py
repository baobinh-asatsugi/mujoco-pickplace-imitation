"""Paired two-way bootstrap over training seeds and episodes."""
import numpy as np


def paired_delta(A, B, n_boot=10_000, seed=0):
    """A, B: (train_seeds, episodes) arrays of 0/1, paired on both axes. Returns mean(A-B), 95% CI."""
    D = np.asarray(A, float) - np.asarray(B, float)
    rng = np.random.default_rng(seed)
    k, n = D.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = D[rng.integers(0, k, k)][:, rng.integers(0, n, n)].mean()
    return float(D.mean()), [float(v) for v in np.percentile(out, [2.5, 97.5])]


def mean_ci(A, **kw):
    return paired_delta(A, np.zeros_like(np.asarray(A, float)), **kw)
