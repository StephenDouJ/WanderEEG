"""Local alignment of spectral response, reaction time and the preceding personal template."""

from .state_store import stage
from functools import lru_cache
import numpy as np
from . import path as u

src = u.u.load("settlement")
rank = u.u.load("proposal")
MODES = ("main", "context", "broad", "score", "pooled", "initial")


def representation(tr, te, w):
    rank.train(tr, te, w)
    for s, d in [("tr", tr), ("te", te)]:
        act, _, risk = rank.route(d, w, s, "allwin", 20)
        w[s + "_head"] = u.u.project(d, w, "head", risk, act, s == "tr")


@lru_cache(None)
def eeg(p, j):
    f, _, ok, rt, loc = u.u.M.trials(p)
    # The last 18 columns are causal deviations, grouped by region, time, band.
    power = f[:j, -18:].reshape(j, 3, 2, 3)
    phasic = power[:, :, 1] - power[:, :, 0]
    good = np.flatnonzero(ok[:j] & (rt[:j] > 0.1) & (rt[:j] < 1))
    old = good[(good < j - 9) & (good >= j - 63)]
    recent = good[good >= j - 9]
    if len(old) < 8 or len(recent) < 4:
        return np.zeros(9)
    prior = phasic[old]
    z = ((phasic - prior.mean(0)) / prior.std(0).clip(0.1)).clip(-3, 3)

    def cov(ix):
        v = np.log(rt[ix]) - loc[ix]
        v = ((v - v.mean()) / max(0.06, v.std())).clip(-2, 2)
        return np.mean(z[ix] * v[:, None, None], axis=0)

    return ((cov(recent) - cov(old)) * len(recent) / 8).ravel()


def memory(d, w, s):
    return np.stack([eeg(int(p), int(j)) for p, j in zip(d.person, d.idx)])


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
    with stage("ledger") as z:
        for s in ("tr", "te"):
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_gain"] = z["fit_" + s + "_context"]
            w[s + "_limit"] = z["fit_" + s + "_memory"]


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
                    margin = {
                        "context": context,
                        "broad": broad,
                        "pooled": (context + broad) / 2,
                    }.get(name, min(broad, context))
                    lo, lf, _, hi, hf, _ = w[s + "_limit"][j]
                    if margin > 0 and ((lf and lo != a) or (hf and hi != a)):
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
