"""All waiting states are proposals. Split marginal displacement and immediate rescue."""

import numpy as np
from functools import lru_cache
from model.common import source
from protocol import dataset, DEV
from . import trajectory as u

src = u.u.load("forced")
base = src.base
anchor = src.anchor
MODES = ("main", "mask", "mean", "hit", "instant", "rank", "initial")


@lru_cache(None)
def fast(p, j):
    assert p in DEV
    go, bad, rt = source(p)
    valid = go[:j] & ~bad[:j] & np.isfinite(rt[:j]) & (rt[:j] > 0.1)
    old = rt[max(0, j - 63) : j - 9][valid[max(0, j - 63) : j - 9]]
    now = rt[j - 9 : j][valid[j - 9 : j]]
    if len(old) < 8 or len(now) < 3:
        return np.zeros(6)
    q = (np.searchsorted(np.sort(old), now) + 0.5) / (len(old) + 1)
    short = (q < 0.3).astype(int)
    runs = np.cumprod(short[::-1]).sum()
    return np.array(
        [
            runs,
            short.mean(),
            (short[:-1] * short[1:]).mean(),
            np.diff(q).std(),
            np.mean(np.diff(q) < 0),
            q[-1] - q.mean(),
        ]
    )


def states(d, w, s):
    st, pol, x = src.extract(d, w, s)
    _, i, k, _, h, _ = st
    ok = pol == 0
    a = w[s + "_score"][i]
    c = w["score_price"][h[i] - 1, k - 1]
    ff = np.array([fast(int(p), int(j)) for p, j in w[s + "_idx"]])
    w[s + "_fast"] = ff
    x = np.c_[x, a, c, a - c, ff[i]]
    return st, pol, (x[ok], i[ok], k[ok], pol[ok], h, (a - c)[ok])


def train(tr, te, w):
    st, act, v = states(tr, w, "tr")
    _, _, ev = states(te, w, "te")
    _, i, k, _, h, _ = st
    meta = dataset()
    m = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    adv = base.a.evaluate_policy(tr, i, k, act, h)
    timely = base.a.evaluate_policy(
        tr.assign(y=y * (m.lead.to_numpy() >= 2)), i, k, act, h
    )
    r = w["tr_score"][i]
    price = w["score_price"][h[i] - 1, k - 1]
    targets = np.c_[y[i] - r, y[i] - adv - price, timely - (r - price)][act == 0]
    w["waiting"] = np.c_[v[1], v[2], targets]
    for tag in ("new", "mask"):
        buf = {"tr_group": w["tr_group"]}
        x, z = v[0].copy(), ev[0].copy()
        if tag == "mask":
            x[:, -6:] = 0.0
            z[:, -6:] = 0.0
        base.fit(buf, v, ev, targets, (x, z))
        for name, value in buf.items():
            if name != "tr_group":
                w[tag + "_" + name] = value


def margin(q, name):
    ok, gap, now, cost, early, u, v, z = q
    assert ok
    gain = gap + now - cost - u - v
    timely = gap + early - z
    if name == "mean":
        return min(gap + now - cost, gap + early)
    if name == "hit":
        return gain
    if name == "instant":
        return gap + now - u
    return min(gain, timely)


def route(d, w, s, name, budget):
    original, _, ref = src.route(d, w, s, "initial", budget)
    if name in ("parent", "initial"):
        return original, None, ref
    score = w[s + "_score"]
    if name == "rank":
        return original, None, score
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    q = w[("mask" if name == "mask" else "new") + "_" + s + "_q"]
    for ix in d.groupby("person").indices.values():
        k = b = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            act = int(original[j])
            m = 0.0
            if b == k:
                if not act and k:
                    m = margin(q[j, k], name)
                pick = 1 if m > 0 else act
            elif k == 0:
                pick = 0
            else:
                assert b - k == 1 and k < h
                follow = anchor.decide(
                    w[s + "_q"][j, k], w["geo_" + s + "_q"][j, k], "main"
                )[0]
                pick = min(act, follow)
            trace[j] = [k, h, pick, m > 0, score[j], b, m]
            out[j] = pick
            k -= pick
            b -= act
            assert 0 <= k < h and 0 <= b - k <= 1
        assert k == b == 0
    return out, trace, score
