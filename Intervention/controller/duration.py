"""A second, neural optimal stopping decision only for the one reserved alert."""

from .state_store import load
import numpy as np

a = load("reserve")


def context(d, b):
    return np.c_[
        b,
        a.history(d, b),
        d.history,
        d.last_err,
        d.go_dev,
        d.go_var,
        d.level,
        d["shift"],
        d.variation,
    ]


def paths(d, b, w, budget):
    q = a.estimates(d, b, w)[0]["main"]
    h = np.zeros(len(b), int)
    k = h.copy()
    old = np.zeros(len(b), bool)
    price = np.zeros(len(b))
    move = b.copy()
    for ix in d.groupby("person").indices.values():
        n = len(ix)
        left = round(n * budget / 100)
        for t, j in enumerate(ix):
            h[j] = n - t
            k[j] = left
            if left:
                c = w["price"][n - t - 1, left - 1]
                price[j] = c
                old[j] = left == n - t or b[j] >= c
                if old[j] and left < n - t:
                    move[j] = c + q[j, left]
                left -= int(old[j])
    slots = h - k
    x = np.c_[context(d, b), slots, h, np.full(len(d), budget)]
    z = ((x - w["stop_mu"]) / w["stop_sd"]).clip(-3, 3)
    co = [w[f"stop_2_{r}"] for r in range(6)]
    limit = w["stop_v"][np.maximum(slots - 1, 0)] + 0.5 * a.predict(z, co).ravel().clip(
        -0.1, 0.1
    )
    release = (~old) & ((slots == 1) | (b >= limit))
    return np.c_[x, price, b - price, limit], old, slots, move, release, price, k


def fit(tr, ref, w):
    rows = []
    target = []
    y = tr.y.to_numpy()
    for budget in (10, 20, 30):
        x, old, slots, move, release, c, k = paths(tr, ref, w, budget)
        for ix in tr.groupby("person").indices.values():
            end = None
            for j in ix[::-1]:
                if release[j]:
                    end = j
                if old[j] and slots[j]:
                    assert end is not None and end > j
                    rows.append(x[j])
                    target.append(y[end] - y[j])
    x = np.array(rows)
    mu = x.mean(0)
    sd = x.std(0).clip(1e-6)
    w.update(optmu=mu, optsd=sd)
    co = a.learn(((x - mu) / sd).clip(-3, 3), np.array(target), 36)
    for j, p in enumerate(co):
        w[f"opt_{j}"] = p
    return w


def roll(d, b, w, budget):
    x, old, slots, move, release, c, k = paths(d, b, w, budget)
    z = ((x - w["optmu"]) / w["optsd"]).clip(-3, 3)
    gain = a.predict(z, [w[f"opt_{i}"] for i in range(6)]).ravel()
    results = {}
    for key, select in [
        ("main", (move < c) & (gain > 0.02)),
        ("zero", (move < c) & (gain > 0)),
        ("free", gain > 0.02),
        ("original", move < c),
    ]:
        rank = b.copy()
        out = old.astype(float)
        status = np.zeros(len(d))
        for ix in d.groupby("person").indices.values():
            pending = False
            for j in ix:
                if not pending and old[j] and slots[j] and select[j]:
                    pending = True
                    out[j] = 0
                    status[j] = -1
                    rank[j] = np.clip(
                        move[j] if move[j] < c[j] else c[j] - 0.001, 0.001, 0.999
                    )
                elif pending and release[j]:
                    pending = False
                    out[j] = 1
                    status[j] = 1
                    if k[j]:
                        rank[j] = min(0.999, c[j] + 0.001)
            assert not pending
        results[key] = (rank, out, np.c_[status, gain, old, move, c, release])
    return results
