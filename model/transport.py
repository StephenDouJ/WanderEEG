"""Fit the source support separately from application to a target recording."""

from itertools import combinations

import numpy as np


def normalize(a):
    b = a.astype(float) - a.mean(0, dtype=float)
    n = np.linalg.norm(b, axis=1, keepdims=True)
    return np.divide(b, n, out=np.zeros_like(b), where=n > 0)


def donor_bank(links):
    """Build fold-restricted references for label transfer from public training reports.

    Each bank uses exactly two training folds. Reports in the other folds
    are never consulted for that bank. Balance windows within each report.
    """
    bank = {}
    for pair in combinations(range(5), 2):
        tr = (links[:, 2] == 1) & np.isin(links[:, 9], pair)
        donors = []
        for person, visit in np.unique(links[tr, :2], axis=0):
            idx = np.flatnonzero(tr & (links[:, 0] == person) & (links[:, 1] == visit))
            _, first, r, n = np.unique(
                links[idx, 5], return_index=True, return_inverse=True, return_counts=True
            )
            y = links[idx[first], 8]
            donors.append((idx, 1.0 / n[r] / len(n), y[r] - y.mean()))
        bank["".join(map(str, pair))] = donors
    return bank


def transfer(x, s, b, h):
    """Match the donor report mass with Sinkhorn scaling."""
    c = x @ s.T
    rms = np.sqrt((c * c).mean())
    k = np.exp(np.clip(c / rms, -6, 6) if rms > 0 else c)
    v = np.ones(len(b))
    target = b * len(x)
    for _ in range(1000):
        A = k * v
        A /= A.sum(1, keepdims=True)
        col = A.sum(0)
        if abs(col - target).max() < 1e-11:
            break
        v *= target / col
    else:
        raise RuntimeError("Sinkhorn did not converge")
    val = A @ h
    return val - val.mean()
