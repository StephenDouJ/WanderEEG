"""History-shrunk continuation gate on a distributional action value for deferring one original alert."""

from .state_store import load
import numpy as np

prior = load("protection")
a = prior.a


def inputs(d, b, w, budget):
    active, st = prior.roll(d, b, w, budget)["main"]
    used = active.copy()
    slots = active.astype(int)
    for ix in d.groupby("person").indices.values():
        used[ix] = active[ix].cumsum() - active[ix]
        slots[ix] = (
            len(ix) - np.arange(len(ix)) - round(len(ix) * budget / 100) + used[ix]
        )
    # Only past decisions, the current snapshot and the original score are available.
    f = np.c_[
        prior.context(d, b),
        d.go_diff,
        d.miss,
        st[:, 1],
        st[:, 4],
        st[:, 7],
        st[:, 8],
        used,
        slots,
    ]
    return active, f, (active > 0) & (used > 0) & (slots > 0), slots


def probability(f, w):
    z = ((f - w["jmean"]) / w["jstd"]).clip(-3, 3)
    p = a.predict(z, [w[f"joint{i}"] for i in range(6)])
    p = np.exp(p - p.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def fit(d, b, w):
    f = []
    for budget in (10, 20, 30):
        _, x, legal, _ = inputs(d, b, w, budget)
        f.append(x[legal])
    p = probability(np.vstack(f), w)
    w["future_q75"] = np.quantile(p[:, 1] + p[:, 3], 0.75)


def apply(d, active, select, release):
    out = active.copy()
    for ix in d.groupby("person").indices.values():
        held = False
        for j in ix:
            if not held and select[j]:
                held = True
                out[j] = 0
            elif held and not active[j] and release[j]:
                held = False
                out[j] = 1
        assert not held
    return out


def roll(d, b, w, budget):
    act, f, legal, s = inputs(d, b, w, budget)
    p = probability(f, w)
    future = p[:, 1] + p[:, 3]
    gain = p[:, 1] - 1.5 * p[:, 2]
    when = b >= w["optprice"][np.maximum(s - 1, 0)]
    r = {"parent": (act, f)}

    def logit(p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return np.log(p) - np.log1p(-p)

    h = logit(d.history.to_numpy())
    v = logit(future)
    for key, weight in [
        ("main", 0.5),
        ("two", 2 / 3),
        ("original", 1.0),
        ("once", 0.5),
    ]:
        pooled = weight * v + (1 - weight) * h
        select = legal & (gain > 0.05) & (pooled > 0)
        if key == "once":
            for ix in d.groupby("person").indices.values():
                select[ix] &= select[ix].cumsum() <= 1
        out = apply(d, act, select, when)
        r[key] = (out, np.c_[out - act, gain, p, s, legal, when, future, pooled])
    return r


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


def project(b, act, limits, price, tau):
    j, t, s = limits
    cost = price[t, s]
    out = b.copy()
    if tau == 0:
        out[j] = np.where(
            act[j] > 0, np.maximum(b[j], cost + 0.0001), np.minimum(b[j], cost - 0.0001)
        )
    else:
        side = 2 * act[j] - 1
        out[j] = cost + side * (
            0.0001 + tau * np.logaddexp(0, (side * (b[j] - cost) - 0.0001) / tau)
        )
    return out


def scores(d, b, w, fit=False):
    teacher = roll(d, b, w, 20)
    out = dict(base=b)
    for key, (act, st) in teacher.items():
        tau = w["tau"]
        limits = bounds(d, act)
        if fit:
            p = w["price"]
            for it in range(60):
                estimate = project(b, act, limits, p, tau)
                updated = a.price_table(estimate)
                if np.max(abs(p - updated)) < 1e-9:
                    break
                if it < 59:
                    p = updated
            assert np.max(abs(p - updated)) < 1e-7
            w["cal_" + key] = p
            w["steps_" + key] = np.array(it + 1)
        out[key] = project(b, act, limits, w["cal_" + key], tau)
    return out, teacher
