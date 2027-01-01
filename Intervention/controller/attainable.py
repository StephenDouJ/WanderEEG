"""Training-only opportunity decomposition into possible win, certain harm and execution regret."""

import numpy as np
from . import trajectory as u

prev = u.u.load("bounds")
src = prev.src
cache = prev.cache
MODES = ("main", "feasible", "mean", "filter", "raw", "rank", "initial")


def train(tr, te, w):
    y = tr.y.to_numpy()
    i, k, b = w["tr_map"].T
    after = np.zeros(len(i))
    for budget in (10, 20, 30):
        a = w["tr_a" + str(budget)]
        count = np.zeros(len(y))
        for ix in tr.groupby("person").indices.values():
            count[ix] = np.cumsum((a[ix] * (1 - y[ix]))[::-1])[::-1]
        m = b == budget
        assert not a[i[m]].any()
        after[m] = count[i[m]]
    can = after > 0
    win = can * y[i]
    harm = (~can) * (1 - y[i])
    regret = win - harm - w["returns"][:, 0]
    assert np.isin(regret, [0, 1]).all()
    w["oracle"] = np.c_[win, harm, regret]
    prev.util.fit(w, w["oracle"], 526, "decomp")


def choose(w, s, row, name):
    gain, harm, regret, a, b, c = w["decomp_" + s][row]
    raw = prev.prior.choose(w, s, row, "raw")
    if name == "raw":
        return raw
    margin = gain - harm - a - b
    if name == "feasible":
        return margin
    if name == "mean":
        return gain - harm - regret
    if name == "filter":
        return min(raw, margin - regret - c)
    return margin - regret - c


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    r = w[s + "_ref"]
    if name in ("parent", "initial"):
        return plan, None, r
    rank = w[s + "_rank"]
    if name == "rank":
        return plan, None, rank
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            action = int(plan[j])
            pick = action
            margin = 0.0
            b = w[s + "_b" + tag][j]
            if k < b and action:
                price = w["cost" + tag][w[s + "_group"][j], b - 1]
                if b == 1 or r[j] <= price:
                    pick = 0
            elif k == b and k and not action:
                row = w[s + "_lookup"][j, budget // 10 - 1]
                assert row >= 0
                margin = choose(w, s, row, name)
                if margin > 0:
                    pick = 1
            trace[j] = [k, h, pick, margin > 0, r[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h and 0 <= b - action - k <= 1
        assert k == 0
    return out, trace, rank


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
