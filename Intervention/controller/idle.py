"""Use personal evidence only at windows left idle by the reference."""

from .state_store import load
from protocol import CACHE
import numpy as np

parent = load("interruption")
a = parent.a

from functools import lru_cache
from model.common import source
from protocol import DEV


@lru_cache(None)
def precursor(p, indices):
    assert p in DEV
    go, bad, rt = source(p)
    with np.load(CACHE / f"{p}.npz") as f:
        x = f["embedding"].astype(float)
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1.0e-8)
    keep = go & ~bad & np.isfinite(rt)
    prior = []
    labels = []
    rows = []
    for t, j in enumerate(indices):
        if t:
            i = indices[t - 1]
            assert i + 9 <= j
            labels.append(int(bad[i : i + 9][~go[i : i + 9]].item()))
        q = x[j - 9 : j][keep[j - 9 : j]]
        v = (
            np.stack([q.mean(0), q[-3:].mean(0) - q[:3].mean(0)])
            if len(q) >= 4
            else None
        )
        y = np.array(labels)
        row = np.zeros((2, 4))
        if v is not None and len(labels) >= 2:
            usable = np.array([u is not None for u in prior])
            pos = [np.flatnonzero(usable & (y == a)) for a in (0, 1)]
            if min(map(len, pos)) > 0:
                vals = [np.stack([prior[i] for i in group]) for group in pos]
                center = np.concatenate(vals, axis=0).mean(0)
                scale = np.sqrt(
                    np.mean((np.concatenate(vals) - center) ** 2, axis=0) + 1e-8
                )
                scale = 0.25 * scale + 0.75 * scale.mean(1, keepdims=True)

                def unit(u):
                    z = (u - center) / scale
                    return z / np.linalg.norm(z, axis=-1, keepdims=True).clip(1e-8)

                cur = unit(v)

                def sim(z):
                    return (cur * unit(z)).sum(-1)

                a0, a1 = vals
                s0 = sim(a0.mean(0))
                s1 = sim(a1.mean(0))
                m = min(map(len, pos))
                row = (
                    np.stack(
                        [
                            s1 - s0,
                            sim(a1[-1]) - sim(a0[-1]),
                            sim(a1).max(0) - sim(a0).max(0),
                            np.abs(s1 - s0),
                        ],
                        axis=1,
                    )
                    * m
                    / (m + 4)
                )
        rows.append(row.ravel())
        prior.append(v)
    return np.vstack(rows)


def memory(d):
    x = np.c_[
        d.go_dev, d.go_var, d.go_diff, d.miss, d.last_err, d.level, d.variation, d.slope
    ]
    out = np.empty((len(d), 2 * x.shape[1]))
    for ix in d.groupby("person").indices.values():
        fast = slow = x[ix[0]]
        for j in ix:
            fast = 0.5 * x[j] + 0.5 * fast
            slow = 0.125 * x[j] + 0.875 * slow
            out[j] = np.r_[x[j] - fast, fast - slow]
    out2 = np.zeros((len(d), 8))
    for p, ix in d.groupby("person").indices.items():
        out2[ix] = precursor(p, tuple(d.idx.values[ix]))
    return np.c_[out[:, 11], out2]


def design(d, ref, w, fit=False):
    x = memory(d)
    if fit:
        w["hmu"] = x.mean(0)
        w["hsd"] = x.std(0).clip(1e-7)
    z = ((x - w["hmu"]) / w["hsd"]).clip(-3, 3)
    if fit:
        y = d.y.to_numpy() - ref
        num = []
        den = []
        for ix in d.groupby("person").indices.values():
            u = z[ix] - z[ix].mean(0)
            num.append(u.T @ (y[ix] - y[ix].mean()) / len(ix))
            den.append((u * u).mean(0) + 1.0)
        num, den = map(np.asarray, (num, den))
        beta = (num.sum(0) - num) / (den.sum(0) - den)
        gain = 2 * beta * num - beta**2 * (den - 1)
        pos = gain.mean(0).clip(0)
        shrink = pos / (pos + gain.std(0) / np.sqrt(len(num)) + 1e-8)
        w["transfer"] = shrink
        w["stability"] = np.array(shrink.mean())
        w["history429"] = num.sum(0) / den.sum(0) * shrink
    incr = 0.5 * z @ w["history429"]
    z = z * w["transfer"]
    f, i, k, old, h = a.states(d, ref, w["p388"])
    x = np.c_[z[i], ref[i], d.history.to_numpy()[i], k / h[i], h[i] / 42, f[:, -3]]
    if fit:
        w["vm"] = x.mean(0)
        w["vs"] = x.std(0).clip(1e-7)
    return incr, ((x - w["vm"]) / w["vs"]).clip(-3, 3), f, i, k, old, h


def learn(d, b, w):
    ref = parent.scores(d, b, w)[0]["main"]
    inc, x, f, i, k, old, h = design(d, ref, w, True)
    y = d.y.to_numpy()
    price = f[:, -3]
    hard = y[i] - a.evaluate_policy(d, i, k, old, h)
    soft = ref[i] - a.evaluate_policy(d.assign(y=ref), i, k, old, h)
    groups = np.array_split(
        np.random.default_rng(433).permutation(d.person.unique()), 3
    )
    target = np.c_[hard - price, soft - price]
    for g, ps in enumerate(groups):
        m = ~np.isin(d.person.to_numpy()[i], ps)
        co = a.learn(x[m], target[m], 433 + g)
        for j, p in enumerate(co):
            w[f"vc{g}_{j}"] = p
    idle = parent.roll(d, b, w, 20)["main"][0] == 0
    w["switch434"] = np.quantile(np.abs(inc[idle]), 0.75)
    w["trainrisk"] = ref + inc * idle


def inputs(d, b, w):
    ref = parent.scores(d, b, w)[0]["main"]
    inc, x, f, i, k, old, h = design(d, ref, w)
    costs = []
    for g in range(3):
        hard, soft = a.predict(x, [w[f"vc{g}_{j}"] for j in range(6)]).T
        costs.append(w["stability"] * (0.1 * hard + 0.25 * soft).clip(-0.04, 0.04))
    cost = np.stack(costs)
    idle = parent.roll(d, b, w, 20)["main"][0] == 0
    inc = inc * idle
    base = ref[i] - f[:, -3]
    margin = base + np.minimum(inc[i], 0.5 * inc[i]) - cost.max(0)
    trial = (base < 0) & idle[i] & (inc[i] > 0)
    robust = np.where(trial, margin - w["switch434"], base)
    free = np.where(trial, margin, base)
    paths = {}
    for name, v in [("main", robust), ("free", free), ("rank", base)]:
        Q = np.full((len(d), a.K + 1), np.nan)
        Q[i, k] = v
        paths[name] = (Q, ref + inc)
    return ref, paths


def route(d, paths, w, budget):
    result = {}
    trace = np.zeros((len(d), 7))
    for key, (Q, risk) in paths.items():
        out = np.zeros(len(d))
        for ix in d.groupby("person").indices.values():
            k = round(len(ix) * budget / 100)
            for step, j in enumerate(ix):
                h = len(ix) - step
                if k in (0, h):
                    take = k == h
                    adv = 0.0
                else:
                    adv = Q[j, k]
                    assert np.isfinite(adv)
                    take = adv >= 0
                if key == "main":
                    price = w["p388"][h - 1, k - 1] if 0 < k < h else 0.0
                    trace[j] = [
                        k,
                        h,
                        take,
                        (0 < k < h and take != (risk[j] >= price)),
                        risk[j],
                        price,
                        adv,
                    ]
                out[j] = take
                k -= int(take)
            assert k == 0
        result[key] = out
    return result, trace


def scores(d, b, w, fit=False):
    ref, paths = inputs(d, b, w)
    actions, state = route(d, paths, w, 20)
    out = dict(parent=ref, base=b)
    for name, act in actions.items():
        limits = parent.bounds(d, act)
        anchor = b + paths[name][1] - ref
        if fit:
            p = w["p388"]
            for it in range(60):
                candidate = parent.project(anchor, act, limits, p, w["tau"])
                newer = a.price_table(candidate)
                if abs(newer - p).max() < 1e-9:
                    break
                p = newer
            else:
                raise ValueError("projection did not converge")
            w["cost401_" + name] = p
        out[name] = parent.project(anchor, act, limits, w["cost401_" + name], w["tau"])
    return out, state, paths
