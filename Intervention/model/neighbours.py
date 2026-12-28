"""Frozen neighbours component. Operates on completed trials."""

import numpy as np
import pandas as pd
from protocol import DATA
from .common import weights
from . import wave_change as parent


def evidence(row, w, k, p, cols):
    bank = w["bank_neighbour_" + str(k)]
    mu, sd = w["scale_neighbour_" + str(k)]
    assert p not in bank[:, -2]
    x = np.clip((row - mu) / sd, -3.0, 3.0)
    z = np.clip((bank[:, :9] - mu) / sd, -3.0, 3.0)
    distance = np.abs(x[:cols] - z[:, :cols]).sum(1)
    nearest = []
    for owner in np.unique(bank[:, -2]):
        indices = np.flatnonzero(owner == bank[:, -2])
        best = indices[distance[indices].argmin()]
        nearest.append((distance[best], bank[best, -1]))
    nearest.sort(key=lambda a: a[0])
    take = [g for r, g in nearest[:7] if r <= w[f"l1_{cols}_{k}"]]
    if len(take) < 3:
        return 0
    return sum(take)


def replay(d, p, w):
    prev = weights(p, "wave_change")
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
    for i, row in enumerate(d.itertuples()):
        if row.idx != last + 9:
            used = False
        last = row.idx
        h = n - i
        revised = b[i]
        protect = False
        use = False
        if 0 < left < h:
            price = grid[h - 1, left] - grid[h - 1, left - 1]
            gap = b[i] - price
            protect = abs(gap) <= 0.01
            if not used and gap < -0.05 and left - 1 >= int(np.floor(0.5 + cap * (h - 1) / n)):
                error = bad[:last][ng[:last]][-4:].mean()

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
                v = [evidence(x, w, k, p, 9) for k in (1, 2)]
                check = [evidence(x, w, k, p, 8) for k in (1, 2)]
                if min(v) >= 0 and any(m >= 2 and c > -2 for m, c in zip(v, check)):
                    used = use = True
                    revised = price + 0.01
            left -= int(gap >= 0)
        elif left == h:
            left -= 1
        if not protect:
            knots, move = w["align_distance_0"]
            revised += np.interp(revised, knots, move)
        scores.append(np.clip(revised, 0.001, 0.999))
        marks.append(use)
    assert left == 0
    return np.asarray(scores)
