"""Frozen distance component. Operates on completed trials."""

import numpy as np
import pandas as pd
from protocol import DATA
from .common import weights
from . import context as parent


def evidence(row, w, k, p):
    bank = w["bank_local"]
    mu, sd = w["scale_local"]
    assert p not in bank[:, -2]
    x = np.clip((row - mu) / sd, -3.0, 3.0)
    z = np.clip((bank[:, :9] - mu) / sd, -3.0, 3.0)
    distance = np.abs(x - z)[:, k].sum(1)
    nearest = []
    for owner in np.unique(bank[:, -2]):
        indices = np.flatnonzero(owner == bank[:, -2])
        best = indices[distance[indices].argmin()]
        nearest.append((distance[best], bank[best, -1]))
    ordered = np.argsort(np.array([pair[0] for pair in nearest]), kind="stable")[:7]
    return np.array([nearest[k][1] for k in ordered])


def replay(d, p, w):
    prev = weights(p, "context")
    b = parent.replay(d, p, prev)
    ref = prev["ref"]
    df = pd.read_csv(DATA / f"beh_{p}_sart.csv")
    ng = df.trigger.to_numpy() != 44
    bad = df["resp.corr"].to_numpy() == 0
    n = len(b)
    cap = left = round(0.2 * n)
    grid = np.zeros((n + 1, cap + 1))
    for h in range(1, n + 1):
        grid[h, 1:] = np.maximum(ref[:, None] + grid[h - 1, :-1], grid[h - 1, 1:]).mean(0)
    scores = []
    marks = []
    last = -100
    used = False

    for i, row in enumerate(d.itertuples()):
        h = n - i
        revised = b[i]
        eligible = True
        changed = False
        if 0 < left < h:
            price = grid[h - 1, left] - grid[h - 1, left - 1]
            gap = b[i] - price
            eligible = abs(gap) > 0.01
            if not used and -0.05 <= gap < 0 and left * n >= n + h * cap:
                error = bad[: row.idx][ng[: row.idx]][-4:].mean()

                def rank(s):
                    if i == 0:
                        return 0.0
                    return 0.5 * np.mean(np.sign(s.iloc[i] - s.iloc[:i].to_numpy()))

                x = np.array(
                    [
                        row.history,
                        error - row.history,
                        row.last_err,
                        rank(d.go_mean),
                        rank(d.go_var),
                        gap,
                        h / n,
                        left / h,
                        row.shift,
                    ]
                )
                v = evidence(x, w, list(range(9)), p)
                other = max(
                    evidence(x, w, k, p).sum() for k in [[0, 1, 5, 6, 7], [5, 6, 7], [0, 5, 6, 7]]
                )
                if v[:3].sum() > 0 and v.sum() >= 2 and v.sum() > other:
                    used = True
                    changed = True
                    revised = price + 0.01
            left -= int(gap >= 0)
        elif left == h:
            left -= 1
        revised = np.clip(revised, 0.001, 0.999)
        if eligible:
            knots, move = w["map_local_0"]
            revised += np.interp(revised, knots, move)
        scores.append(np.clip(revised, 0.001, 0.999))
        marks.append(changed)
    assert left == 0
    return np.asarray(scores)
