"""Margin-constrained option decisions and inverse projection for the option to defer one alert."""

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


stop = load("stopping")


def values(x, w):
    z = ((x - w["optmu"]) / w["optsd"]).clip(-3, 3)
    single = a.predict(z, [w[f"opt_{i}"] for i in range(6)]).ravel()
    u = ((x - w["crossmu"]) / w["crosssd"]).clip(-3, 3)
    gain = a.predict(u, [w[f"cross{i}"] for i in range(6)]).ravel()
    return gain, single


def online(d, old, slots, release, gain):
    # Track all hypothetical postponements independently of the actual policy.
    # The next contiguous window reveals the previous No-Go outcome, never the current one.
    adj = np.zeros(len(d))
    count = np.zeros(len(d))
    idx = d.idx.to_numpy()
    prev = d.last_err.to_numpy()
    for ix in d.groupby("person").indices.values():
        batch = []
        n = 0
        error = 0.0
        for j, t in zip(ix, ix[1:]):
            seen = idx[t] - idx[j] == 9
            if old[j] and slots[j] and seen:
                batch.append(prev[t] + gain[j])
            if release[j] and batch:
                if seen:
                    error += prev[t] - np.mean(batch)
                    n += 1
                batch = []
            adj[t] = error / (8 + n)
            count[t] = n
    return adj, count


def roll(d, b, w, budget):
    x, old, slots, move, release, c, k = paths(d, b, w, budget)
    gain, single = values(x, w)
    lo, hi = w["iqr"]
    eligible = (b - c >= lo) & (b - c <= hi)
    adj, n = online(d, old, slots, release, gain)
    penalty = 0.5 * abs(gain - single)
    results = {}
    for key, adv in [
        ("cost", gain + adj - penalty - (b - c).clip(min=0)),
        ("original", gain + adj - penalty),
    ]:
        select = eligible & (adv > 0.02)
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
        results[key] = (
            rank,
            out,
            np.c_[
                status, gain, old, move, c, release, single, eligible, adj, n, penalty
            ],
        )
    return results


def bounds(d, action):
    # A sequential scan, using only the known horizon and actions strictly before t.
    h = np.zeros(len(d), int)
    k = h.copy()
    for ix in d.groupby("person").indices.values():
        h[ix] = np.arange(len(ix), 0, -1)
        k[ix] = round(0.2 * len(ix)) - np.r_[0, np.cumsum(action[ix][:-1])].astype(int)
    assert np.all((k >= 0) & (k <= h))
    j = np.flatnonzero((k > 0) & (k < h))
    return j, h[j] - 1, k[j] - 1


def project(b, act, limits, price):
    j, t, s = limits
    cost = price[t, s]
    out = b.copy()
    out[j] = np.where(
        act[j] > 0, np.maximum(b[j], cost + 0.0001), np.minimum(b[j], cost - 0.0001)
    )
    return out


def scores(d, b, w, fit=False):
    teacher = roll(d, b, w, 20)
    out = dict(base=b, cost=teacher["cost"][0], original=teacher["original"][0])
    for key, name in [("main", "cost"), ("project", "original")]:
        act = teacher[name][1]
        limits = bounds(d, act)
        if fit:
            p = w["price"]
            for it in range(60):
                estimate = project(b, act, limits, p)
                updated = a.price_table(estimate)
                if np.max(abs(p - updated)) < 1e-9:
                    break
                if it < 59:
                    p = updated
            assert np.max(abs(p - a.price_table(estimate))) < 1e-7
            w["cal_" + key] = p
            w["steps_" + key] = np.array(it + 1)
        out[key] = project(b, act, limits, w["cal_" + key])
    return out, teacher
