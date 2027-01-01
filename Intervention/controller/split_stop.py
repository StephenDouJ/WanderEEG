"""Cross-fitted stopping returns for the option to defer one alert."""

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


def fit(tr, ref, w):
    groups = np.array_split(
        np.random.default_rng(36).permutation(tr.person.unique()), 3
    )
    group = np.zeros(len(tr), int)
    limits = {}
    for g, ids in enumerate(groups):
        held = tr.person.isin(ids).to_numpy()
        group[held] = g
        sub = tr.loc[~held].reset_index(drop=True)
        inner = stop.fit(sub, ref[~held], dict(price=w["price"]))
        for budget in (10, 20, 30):
            val = tr.loc[held].reset_index(drop=True)
            z = paths(val, ref[held], dict(w, **inner), budget)
            limits.setdefault(budget, np.zeros(len(tr)))[held] = z[0][:, -1]
    rows = []
    trace = []
    y = tr.y.to_numpy()
    for budget in (10, 20, 30):
        x, old, slots, move, release, c, k = paths(tr, ref, w, budget)
        x[:, -1] = limits[budget]
        cross = (~old) & ((slots == 1) | (ref >= x[:, -1]))
        for ix in tr.groupby("person").indices.values():
            end = alt = None
            for j in ix[::-1]:
                if release[j]:
                    end = j
                if cross[j]:
                    alt = j
                if old[j] and slots[j]:
                    assert end > j and alt > j
                    rows.append(x[j])
                    trace.append(
                        [j, budget, group[j], end, alt, y[end] - y[j], y[alt] - y[j]]
                    )
    t = np.array(trace)
    x = np.array(rows)
    mu = x.mean(0)
    sd = x.std(0).clip(1e-6)
    co = a.learn(((x - mu) / sd).clip(-3, 3), t[:, -1], 36)
    w.update(crossmu=mu, crosssd=sd, cross_trace=t, cross_rows=x, cross_group=group)
    for j, p in enumerate(co):
        w[f"cross{j}"] = p
    return w


def values(x, w):
    z = ((x - w["optmu"]) / w["optsd"]).clip(-3, 3)
    single = a.predict(z, [w[f"opt_{i}"] for i in range(6)]).ravel()
    u = ((x - w["crossmu"]) / w["crosssd"]).clip(-3, 3)
    gain = a.predict(u, [w[f"cross{i}"] for i in range(6)]).ravel()
    return gain, single


def roll(d, b, w, budget):
    x, old, slots, move, release, c, k = paths(d, b, w, budget)
    gain, single = values(x, w)
    lo, hi = w["iqr"]
    eligible = (b - c >= lo) & (b - c <= hi)
    results = {}
    for key, select in [
        ("main", eligible & (gain > 0.02)),
        ("agree", eligible & (gain > 0.02) & (single > 0.02)),
        ("free", gain > 0.02),
        ("scalar", eligible & (single > 0.02)),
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
        results[key] = (
            rank,
            out,
            np.c_[status, gain, old, move, c, release, single, eligible],
        )
    return results
