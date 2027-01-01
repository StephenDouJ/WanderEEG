"""Filter the borrowing decision using the expected loss from mandatory cancellation."""

import numpy as np
from . import trajectory as u

util = u.u.load("time_model")
old = util.old
src = util.src
MODES = ("main", "total", "final", "safe", "reserve", "initial")
cache = util.cache


def labels(tr, w):
    i, l = w["times"][:, :2].astype(int).T
    y = tr.y.to_numpy()
    assert (i == w["tr_map"][:, 0]).all()
    forced = np.zeros(len(i), bool)
    for budget, key in [(10, "low"), (20, "nominal"), (30, "high")]:
        orig = w["tr_" + key]
        remain = np.zeros(len(tr))
        for ix in tr.groupby("person").indices.values():
            remain[ix] = orig[ix][::-1].cumsum()[::-1]
        b = w["tr_map"][:, 2] == budget
        assert (orig[l[b]] == 1).all()
        forced[b] = remain[l[b]] == 1
    gain = y[i] * (1 - y[l])
    loss = (1 - y[i]) * y[l]
    w["forced"] = forced
    return np.c_[gain, loss, loss * forced]


def train(tr, te, w):
    w["outcomes"] = labels(tr, w)
    util.fit(w, w["outcomes"], 526, "damage")
    for s in ("tr", "te"):
        j, k, b = w[s + "_map"].T
        w[s + "_lookup"] = np.full((len(w[s + "_idx"]), 3), -1)
        w[s + "_lookup"][j, b // 10 - 1] = np.arange(len(j))


def proposal(w, s, budget, j, k, name):
    initial = old.time.proposal(w, s, budget, j, k, "short")
    if initial <= 0:
        return initial
    r = w[s + "_lookup"][j, budget // 10 - 1]
    assert r >= 0 and k == w[s + "_map"][r, 1]
    gain, loss, forced, sd, _, sf = w["damage_" + s][r]
    if name == "reserve":
        return initial if k > 1 else 0.0
    if name == "final" and k > 1:
        return initial
    if name == "total":
        return min(initial, gain - loss)
    if name == "safe":
        return min(initial, gain - forced - sd - sf)
    return min(initial, gain - forced)


def route(d, w, s, name, budget):
    orig = w[s + "_" + {10: "low", 20: "nominal", 30: "high"}[budget]]
    if name in ("parent", "initial"):
        return old.route(d, w, s, "main", budget)[0], None, w[s + "_ref"]
    score = w[s + "_score"]
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    tag = "score"
    for ix in d.groupby("person").indices.values():
        k = b = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            table = w[f"table_{tag}_{budget}"][w[s + "_group"][j]]
            act = int(orig[j])
            pick = act
            m = 0.0
            if k == b and not act and k:
                m = proposal(w, s, budget, j, k, name)
                pick = int(m > 0)
            elif k < b and act:
                pick = int(b > 1 and score[j] > table[b - 1])
            trace[j] = [k, h, pick, m > 0, score[j], b, m]
            out[j] = pick
            k -= pick
            b -= act
            assert 0 <= k < h and 0 <= b - k <= 1
        assert k == b == 0
    return out, trace, w[s + "_ref"]


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
