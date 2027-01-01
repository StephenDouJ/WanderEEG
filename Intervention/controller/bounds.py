"""Separate the two observed reward residuals from the predicted opportunity cost."""

from .state_store import stage
import numpy as np
from . import trajectory as u

prior = u.u.load("residual")
src = prior.src
util = prior.util
MODES = ("main", "noinstant", "nofuture", "mean", "joint", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        tr.person.nunique() == 23
        and p not in set(tr.person)
        and "y" not in te
        and "lead" not in te
    )
    with stage("residual") as z:
        w = {
            k[4:]: z[k]
            for k in z.files
            if k.startswith("fit_") and not k.startswith("fit_critic_net")
        }
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
            a, _, raw = prior.route(d, w, s, "raw", 20)
            w[s + "_rank"] = src.project(d, w, "raw", raw, a, False)
            if s == "te":
                np.testing.assert_allclose(w[s + "_rank"], z["raw"], rtol=0, atol=1e-12)
    return w


def train(tr, te, w):
    i = w["tr_map"][:, 0]
    l = w["ends"]
    risk = w["tr_ref"]
    y = tr.y.to_numpy()
    err = y - risk
    cost = w["tr_interval_features"][:, 1]
    gap = risk[i] - cost
    targets = np.c_[err[i], err[l], risk[l] - cost, w["returns"][:, 1] - gap]
    np.testing.assert_allclose(
        gap + targets[:, 0] - targets[:, 1] - targets[:, 2],
        w["returns"][:, 0],
        rtol=0,
        atol=1e-12,
    )
    w["innovations"] = targets
    util.fit(w, targets, 526, "split")


def choose(w, s, row, name):
    gap = w[s + "_interval_features"][row, 2]
    r, c, delay, early, a, b, d, t = w["split_" + s][row]
    if name == "mean":
        a = b = d = t = 0.0
    if name == "noinstant":
        r = a = 0.0
    if name == "nofuture":
        c = b = 0.0
    soft = gap - delay
    net = soft + r - c - np.sqrt(a * a + b * b + d * d)
    timely = gap + early - t
    if name == "joint":
        return min(net, timely)
    return min(soft - d, net, timely)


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
