"""Query fixed 10% and 30% nominal ledgers for revealed budget preferences."""

from .state_store import stage
import numpy as np
from . import path as u

src = u.u.load("settlement")
rank = u.u.load("proposal")
MODES = ("main", "context", "broad", "score", "strict", "initial")


def representation(tr, te, w):
    rank.train(tr, te, w)
    for s, d in [("tr", tr), ("te", te)]:
        act, _, risk = rank.route(d, w, s, "allwin", 20)
        w[s + "_head"] = u.u.project(d, w, "head", risk, act, s == "tr")


def memory(d, w, s):
    data = []
    for key, fraction in [("low", 0.1), ("high", 0.3)]:
        a = w[s + "_" + key]
        status = np.zeros((len(d), 3))
        for ix in d.groupby("person").indices.values():
            k = round(len(ix) * fraction)
            for t, j in enumerate(ix):
                h = len(ix) - t
                status[j] = [a[j], 0 < k < h, k / h]
                k -= int(a[j])
            assert k == 0
        data.append(status)
    return np.column_stack(data)


def train(tr, te, w):
    representation(tr, te, w)
    x, y, live, ends = src.examples(tr, w, "tr")
    test = src.examples(te, w, "te")[0]
    for s, d in [("tr", tr), ("te", te)]:
        w[s + "_memory"] = memory(d, w, s)
    x = np.c_[x, w["tr_memory"]]
    test = np.c_[test, w["te_memory"]]
    groups = w["tr_group"]
    out = np.zeros((len(tr), 4))
    hold = []
    for i in range(3):
        v = groups == i
        m = ~v & live
        mu = x[m].mean(0)
        sd = x[m].std(0).clip(1e-7)
        z = lambda v: ((v - mu) / sd).clip(-3, 3)
        fits = []
        for seed in (509, 510):
            model = u.u.a.learn(z(x[m]), y[m], seed)
            for k, a in enumerate([mu, sd, *model]):
                w[f"model{i}_{seed}_{k}"] = a
            fits.append(u.u.a.predict(z(x[v]), model))
            hold.append(u.u.a.predict(z(test), model))
        out[v] = np.c_[np.mean(fits, 0), np.std(fits, 0)]
    w["tr_context"] = out
    w["te_context"] = np.c_[np.mean(hold, 0), np.std(hold, 0)]
    with stage("settlement") as z:
        for s in ("tr", "te"):
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_gain"] = z["fit_" + s + "_gain"]


def route(d, w, s, name, budget):
    risk = w[s + "_ref"]
    nom = w[s + "_nominal"]
    if budget != 20:
        return w[s + ("_low" if budget == 10 else "_high")], None, risk
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(0.2 * len(ix))
        g = str(w[s + "_group"][ix[0]])
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = int(nom[j])
            pick = a
            reason = 0
            assert r == w[s + "_budget"][j]
            margin = 0.0
            if name not in ("parent", "initial", "score"):
                if k == 0 or k == h:
                    pick = int(k == h)
                    reason = 3
                elif (k > r and not a) or (k < r and a):
                    left = abs(k - r)
                    n = r if a else h - r
                    val = 1 - risk[j] if a else risk[j]
                    margin = val - w[("sell" if a else "buy") + g][n - 1, left - 1]
                    if margin >= 0:
                        pick = 1 - a
                        reason = 2
                elif k == r and 0 < r < h:
                    gap = abs(risk[j] - w["anchor_price"][h - 1, r - 1])

                    def value(key):
                        mu, early, sd, sd2 = w[s + "_" + key][j]
                        return min(mu - sd - gap, early - sd2)

                    broad = value("gain")
                    context = value("context")
                    margin = broad if name == "broad" else context
                    if name in ("main", "strict"):
                        lo, lf, _, hi, hf, _ = w[s + "_memory"][j]
                        votes = int(lf and lo != a) + int(hf and hi != a)
                        if votes < (2 if name == "strict" else 1):
                            margin = 0.0
                    if margin > 0:
                        pick = 1 - a
                        reason = 1
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, reason == 1, risk[j], r, margin]
            out[j] = pick
            k -= pick
            r -= a
        assert k == r == 0
    return out, trace, risk if name in ("parent", "initial") else w[s + "_head"]


def candidate(tr, te, ref, b):
    w = u.cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
