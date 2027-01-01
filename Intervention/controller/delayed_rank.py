"""Refine the order of deferred decisions via a cross-fitted policy advantage."""

from .state_store import stage
import numpy as np
from . import state as u

MODES = ("main", "raw", "broad", "tail", "initial")
from model.common import source


def timing(p, j):
    go, bad, rt = source(p)
    stop = np.flatnonzero(~go[:j])
    t = stop[-1]
    lag = j - 1 - t
    m = go[:j] & ~bad[:j] & np.isfinite(rt[:j]) & (rt[:j] > 0.1)
    v = np.log(np.maximum(np.nan_to_num(rt[:j]), 0.1))
    ix = np.flatnonzero(m)[-48:]
    if len(ix) < 4:
        return np.zeros(10)
    loc = np.median(v[ix])
    scale = max(0.075, 1.4826 * np.median(abs(v[ix] - loc)))
    val = ((v - loc) / scale).clip(-3, 3)
    # Estimate two personal recovery curves from completed stops, before the present stop.
    count = np.full((2, 2), 3.0)
    sumv = np.zeros((2, 2))
    for b, e in zip(stop[-13:][:-1], stop[-13:][1:]):
        for z in range(b + 1, min(b + 7, e)):
            if m[z]:
                k = (int(bad[b]), int(z - b > 2))
                count[k] += 1
                sumv[k] += val[z]
    post = np.flatnonzero(m[t + 1 :]) + t + 1
    pre = np.flatnonzero(m[:t])[-3:]
    start = val[pre].mean() if len(pre) else 0.0
    end = val[post[-2:]].mean() if len(post) else 0.0
    b = int(bad[t])
    expected = sumv[b] / count[b]
    res = val[post] - expected[(post - t > 2).astype(int)]
    shock = np.exp(-lag / 3.0)
    return np.array(
        [
            shock,
            b,
            b * shock,
            start,
            end,
            float(len(post) > 0),
            res[:2].mean() if len(post) else 0.0,
            res[-2:].mean() if len(post) else 0.0,
            expected[0] - expected[1],
            (expected[0] - expected[1]) * shock,
        ]
    )


def features(d):
    return np.stack([timing(int(p), int(j)) for p, j in zip(d.person, d.idx)])


def targets(d):
    y = d.y.to_numpy()
    value = np.zeros(len(y))
    live = np.zeros(len(y), bool)
    for ix in d.groupby("person").indices.values():
        # With k uniform slots, spending instead of waiting cancels all but one
        # expected future reward for every 0<k<h. Last window is forced.
        x = y[ix]
        value[ix[:-1]] = x[:-1] - np.cumsum(x[:0:-1])[::-1] / np.arange(
            len(ix) - 1, 0, -1
        )
        live[ix[:-1]] = True
    return np.c_[y, value], live


def train(tr, te, w):
    X = features(tr)
    test = features(te)
    Y, valid = targets(tr)
    oof = np.zeros_like(Y, dtype=float)
    pred = []
    for number, group in enumerate(
        np.array_split(np.random.default_rng(487).permutation(tr.person.unique()), 3)
    ):
        held = np.isin(tr.person.values, group)
        m = ~held & valid
        mu = X[m].mean(0)
        sd = X[m].std(0).clip(1e-7)
        z = lambda v: ((v - mu) / sd).clip(-3, 3)
        net = u.a.learn(z(X[m]), Y[m], 487)
        for t, v in enumerate([mu, sd, *net]):
            w[f"model{number}_{t}"] = v
        oof[held] = u.a.predict(z(X[held]), net)
        pred.append(u.a.predict(z(test), net))
    for s, est in [("tr", oof), ("te", np.mean(pred, axis=0))]:
        w[s + "_outputs"] = est
        w[s + "_proposal"] = np.c_[est.mean(1), est[:, 0]]


def paired(tr, w):
    q = w["tr_main"]
    wait = np.zeros(len(tr), bool)
    for ix in tr.groupby("person").indices.values():
        k = round(len(ix) * 0.2)
        for i, j in enumerate(ix):
            a = u.at(q, j, k, len(ix) - i)
            k -= a
            wait[j] = not a
    w["edge"] = np.quantile(w["tr_rank486"], [0.6, 0.8])
    x = np.c_[w["tr_rank486"], w["tr_proposal"], tr.y.to_numpy()]
    a = []
    for ix in tr.groupby("person").indices.values():
        m = ix[wait[ix]]
        a.append((x[m] - x[m].mean(0)) / np.sqrt(len(m)))
    x = np.vstack(a)
    v = x[:, 0]
    slope = v @ x[:, 1:3] / (v @ v + 1.0e-10)
    resid = x[:, 1:3] - np.outer(v, slope)
    beta = (resid.T @ x[:, -1]) / ((resid**2).sum(0) + 0.05)
    w["beta"] = np.maximum(beta, 0)
    w["slope"] = slope
    w["center"] = np.mean(
        w["tr_proposal"][wait] - np.outer(w["tr_rank486"][wait], slope), 0
    )
    w["disp"] = np.std(v) * np.sqrt(wait.sum() / tr.person.nunique())
    w["rscale"] = np.std(resid, axis=0) * np.sqrt(wait.sum() / tr.person.nunique())


def route(d, w, s, name, budget):
    q = w[s + "_main"]
    base = w[s + "_ref"] if name == "parent" else w[s + "_rank486"]
    col = 0
    residual = w[s + "_proposal"][:, col] - w["slope"][col] * base - w["center"][col]
    coef = w["disp"] / (w["rscale"][col] + 1.0e-7)
    delta = (coef * residual).clip(-w["disp"], w["disp"]) * 0.25
    if name in ("main", "broad", "tail"):
        edge = w["edge"][int(name != "broad")]
        if name == "tail":
            delta = np.where(base < edge, np.minimum(delta, (edge - base) * 0.9), 0.0)
        else:
            delta = np.where(base >= edge, np.maximum(delta, (edge - base) * 0.9), 0.0)
    score = base.copy()
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = u.at(q, j, k, h)
            if name != "parent" and budget != 20:
                a = int(w[s + ("_low" if budget == 10 else "_high")][j])
            if name not in ("initial", "parent") and not a:
                score[j] += delta[j]
            assert 0 <= k - a < h
            trace[j] = [k, h, a, 0, score[j], k, delta[j]]
            out[j] = a
            k -= a
        assert k == 0
    return out, trace, score


def cache(tr, te, ref):
    w = u.inputs(tr, te, ref)
    p = int(te.person.iloc[0])
    with stage("regularized") as z:
        for s, key in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank486"] = z[key]
            for x in ["low", "high"]:
                w[s + "_" + x] = z["fit_" + s + "_" + x]
    return w


def candidate(tr, te, ref, b):
    w = cache(tr, te, ref)
    train(tr, te, w)
    paired(tr, w)
    return u.run(tr, te, ref, b, w, route, MODES)
