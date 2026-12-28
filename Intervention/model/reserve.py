"""Frozen reserve component. Operates on completed trials."""

import numpy as np
from .common import source, lower, weights, Bellman
from . import boundary as parent


def replay(d, p, w):
    assert "y" not in d and all(d.person == p)
    par = weights(p, "boundary")
    b = parent.replay(d, p, par)
    go, bad, _ = source(p)
    n = len(d)
    left = free = round(0.2 * n)
    v = Bellman(par["ref"], n)
    out = []
    marks = []
    raw = []
    used = False
    old = None
    for i, r in enumerate(d.itertuples()):
        h = n - i
        u = np.array([r.go_mean, r.go_var, r.shift, r.variation])
        score = b[i]
        flag = False
        price = v[h - 1, left] - v[h - 1, left - 1] if h > left > 0 else 0.0
        if left and (h == left or score >= price):
            if h > left and old is not None and not used and i - old[0] <= 2:
                k, start, last, vec = old
                assert start + 9 <= r.idx
                hit = bad[start : start + 9][~go[start : start + 9]].item()
                x = np.r_[
                    h / n,
                    left / h,
                    score - price,
                    r.history,
                    1.0 / (i - k),
                    float(hit),
                    score - last,
                    u - vec,
                ]
                if lower(x, w["cost_reserve"]) > 0:
                    flag = used = True
                    score -= score - price + 0.01
            old = (i, r.idx, b[i], u)
            left -= 1
        marks.append(flag)
        raw.append(score)
        if h > free > 0:
            reserve = v[h - 1, free] - v[h - 1, free - 1]
            delta = w["tab_reserve_2"][n, h, free]
            if abs(score - reserve) <= 2 * abs(delta):
                score += delta
            free -= int(raw[-1] >= reserve)
        elif free == h:
            free -= 1
        out.append(score)
    assert left == free == 0
    return np.array(out)
