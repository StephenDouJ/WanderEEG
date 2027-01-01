"""Score only: conditional revealed preferences of a frozen resource-constrained neural policy."""

import numpy as np
from . import trajectory as u

base = u.u.load("positive")
src = base.src
B = base.B
MODES = ("main", "all", "up", "down", "forced", "rank", "initial")


def cache(tr, te):
    w = base.cache(tr, te)
    return {
        k: v
        for k, v in w.items()
        if any(
            k.startswith(s + "_" + a)
            for a in ["a", "b", "idx", "group", "rank", "ref"]
            for s in ("tr", "te")
        )
    }


def train(tr, te, w):
    for s, d in [("tr", tr), ("te", te)]:
        h = np.zeros(len(d))
        for ix in d.groupby("person").indices.values():
            h[ix] = np.arange(len(ix), 0, -1)
        acts = np.column_stack([w[s + "_a" + str(b)] for b in B])
        rates = np.column_stack([w[s + "_b" + str(b)] / h for b in B])
        x = acts - rates
        w[s + "_x"] = x
        w[s + "_forced"] = acts[:, 1] - 0.2
        assert np.all(x[(rates == 1) | (rates == 0)] == 0)
    for name in ["main", "all", "forced"]:
        X = w["tr_" + ("forced" if name == "forced" else "x")].reshape(len(tr), -1)
        if name == "main":
            X = X[:, 1:2]
        f = np.c_[X, tr.y.values - w["tr_rank"]]
        for ix in tr.groupby("person").indices.values():
            f[ix] -= f[ix].mean(0)
        coef = []
        for g in range(4):
            z = f[w["tr_group"] != g]
            x = z[:, :-1]
            y = z[:, -1]
            # Non-negative ridge calibrated on centered training-person returns only.
            from scipy.optimize import nnls

            coef.append(
                nnls(
                    np.vstack([x, np.eye(x.shape[1]) * np.sqrt(x.shape[1])]),
                    np.r_[y, np.zeros(x.shape[1])],
                )[0]
            )
        w["coef_" + name] = np.array(coef)


def risk(w, s, name):
    rank = w[s + "_rank"]
    if name == "rank":
        return rank
    key = name if name in ("all", "forced") else "main"
    x = w[s + "_forced"][:, None] if key == "forced" else w[s + "_x"]
    if key == "main":
        x = x[:, 1:2]
    add = np.sum(x * w["coef_" + key][w[s + "_group"]], axis=1)
    if name == "up":
        add = add.clip(0)
    if name == "down":
        add = add.clip(max=0)
    return np.clip(rank + add, 0, 1)


def route(d, w, s, name, budget):
    plan = w[s + "_a" + str(budget)]
    if name in ("initial", "parent"):
        return plan, None, w[s + "_ref"]
    score = risk(w, s, name)
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        h = np.arange(len(ix), 0, -1)
        b = w[s + "_b" + str(budget)][ix]
        ref = w[s + "_rank"][ix]
        trace[ix] = np.c_[
            b, h, plan[ix], np.zeros(len(ix)), ref, score[ix], score[ix] - ref
        ]
    return plan, trace, score


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
