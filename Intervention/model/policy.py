"""Frozen policy component. Operates on completed trials."""

import numpy as np
from protocol import CACHE
from .common import source, lower, weights, Bellman, auxiliary
from . import timing as parent


def replay(d, p, w):
    assert "y" not in d and all(d.person == p)
    par = weights(p, "timing")
    b = parent.replay(d, p, par)
    med = auxiliary(p, d.idx)
    go, bad, rt = source(p)
    with np.load(CACHE / "erp" / f"{p}.npz") as z:
        x = z["erp"].astype(float)
        ms = z["ms"]
    n = len(d)
    cap = left = free = round(0.2 * n)
    v = Bellman(par["ref"], n)
    out = []
    marks = []
    used = False
    held = False
    releases = []
    hits = miss = 0
    old = None
    last_take = False
    for i, r in enumerate(d.itertuples()):
        h = n - i
        j = r.idx
        start = j - 9
        score = b[i]
        flag = False
        rel = False
        if old is not None:
            a0 = old.idx
            assert a0 + 9 <= j
            err = bad[a0 : a0 + 9][~go[a0 : a0 + 9]].item()
            if last_take:
                hits += err
            else:
                miss += err
        mat = x[:j]
        ok = (
            go[:j]
            & ~bad[:j]
            & np.isfinite(rt[:j])
            & (np.ptp(mat[:, 3], axis=1) <= 100)
            & (np.ptp(mat[:, :3], axis=2).max(1) <= 150)
        )
        key = ok & (rt[:j] * 1000 <= ms[-1]) & (rt[:j] * 1000 - 200 >= ms[0])

        def count(u):
            m0 = u[start:].sum()
            return m0 if m0 >= 4 and u[:start].sum() >= 16 else 0

        c = cap - left
        price = v[h - 1, left] - v[h - 1, left - 1] if h > left > 0 else 0.0
        gap = score - price if h > left > 0 else 0.0
        extra = c + 1 - (i + 1) * cap / n
        last_take = (left == h) or (h > left > 0 and score >= price)
        row = np.array(
            [
                score,
                h / n,
                left / h,
                gap,
                left,
                c,
                (hits + 1) / (c + 2),
                (miss + 1) / (i - c + 3),
                c - hits,
                extra,
                r.history,
                r.last_err,
                r.miss,
                r.go_mean,
                r.go_dev,
                r.go_var,
                r.go_diff,
                r.shift,
                r.slope,
                r.level,
                old is None or old.idx != start,
                count(ok),
                count(key),
            ]
        )
        if last_take and h > left > 0 and extra > 1e-8 and not used:
            val = lower(row, w["post_0"])
            if val > 0:
                used = True
                if med[i] < w["protect_guard"][0]:
                    score -= gap + np.clip(val, 0.0001, 0.05)
                    flag = held = True
        if not last_take and held:
            slots = h - left
            rel = slots == 1 or lower(row, w["predict_0"]) >= w["value_stop"][slots - 1, 0]
            if slots > 1:
                cost = v[h - 1, left + 1] - v[h - 1, left]
                if (score >= cost) != rel:
                    score = cost + 0.01 if rel else cost - 0.01
            if rel:
                held = False
        left -= int(last_take)
        old = r
        marks.append(flag)
        releases.append(rel)
        if h > free > 0:
            reserve = v[h - 1, free] - v[h - 1, free - 1]
            delta = w["price_new_0"][n, h, free]
            take = score >= reserve
            if abs(score - reserve) <= 2 * abs(delta):
                score += delta
            free -= int(take)
        elif free == h:
            free -= 1
        out.append(score)
    assert left == free == 0 and not held
    return np.array(out)
