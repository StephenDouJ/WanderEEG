"""Monte Carlo option interruption after a learned deferral."""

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


def extra(d, b, w, s):
    gap = b - w["optprice"][np.maximum(s - 1, 0)]
    core = np.c_[b, gap, s, d.history, d.last_err, d.miss]
    rt = np.c_[d.go_dev, d.go_diff, d.go_var]
    eeg = np.c_[d.level, d["shift"], d.slope, d.variation]
    return gap, dict(
        main=np.c_[core, rt, eeg], rt=np.c_[core, rt], eeg=np.c_[core, eeg]
    )


def fit(d, b, w):
    samples = []
    y = d.y.to_numpy()
    for budget in (10, 20, 30):
        act, f, legal, s = inputs(d, b, w, budget)
        gap, x = extra(d, b, w, s)
        rows = []
        rewards = []
        for ix in d.groupby("person").indices.values():
            nxt = None
            for j in ix[::-1]:
                if act[j]:
                    continue
                if gap[j] < 0 and nxt is not None:
                    rows.append(j)
                    rewards.append(y[j] - y[nxt])
                if gap[j] >= 0:
                    nxt = j
        samples.append((x, rows, rewards))
    for k in x:
        mat = np.vstack([u[k][i] for u, i, y0 in samples])
        mu = w[k + "mu"] = mat.mean(0)
        sd = w[k + "sd"] = mat.std(0) + 1e-7
        pars = a.learn(
            ((mat - mu) / sd).clip(-3, 3),
            np.concatenate([y0 for u, i, y0 in samples]),
            388,
        )
        for i, c in enumerate(pars):
            w[k + str(i)] = c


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
    gain = p[:, 1] - 1.5 * p[:, 2]
    gap, x = extra(d, b, w, s)
    when = gap >= 0
    select = legal & (gain > 0.05) & (p[:, 1] + p[:, 3] + d.history.to_numpy() > 1)
    r = {"parent": (apply(d, act, select, when), f)}
    for ix in d.groupby("person").indices.values():
        select[ix] &= select[ix].cumsum() <= 1
    r["once"] = (apply(d, act, select, when), f)
    for k, mat in x.items():
        z = ((mat - w[k + "mu"]) / w[k + "sd"]).clip(-3, 3)
        adv = a.predict(z, [w[k + str(i)] for i in range(6)]).ravel()
        out = apply(d, act, select, when | (adv > 0.1))
        r[k] = (out, np.c_[out - act, gain, p, s, legal, when, adv])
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
