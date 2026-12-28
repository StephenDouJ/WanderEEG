"""Frozen corroboration component. Operates on completed trials."""

import numpy as np


def replay(s, aux, ref, cut):
    n = len(s)
    cap = round(0.2 * n)
    left = cap
    step = np.std(ref) / 4
    table = np.zeros((n + 1, cap + 1))
    for i in range(n):
        for j in range(1, cap + 1):
            table[i + 1, j] = np.maximum(ref + table[i, j - 1], table[i, j]).mean()
    scores = s.copy()
    for i, raw in enumerate(s):
        h = n - i
        if left == 0:
            break
        if left == h:
            left -= 1
            continue
        price = table[h - 1, left] - table[h - 1, left - 1]
        if raw < price:
            continue
        left -= 1
        need = int(np.floor(cap * (h - 1) / n + 0.5))
        if left < need and raw - price <= step and aux[i] <= cut:
            scores[i] = max(0.001, raw - step)
    assert left == 0
    return scores
