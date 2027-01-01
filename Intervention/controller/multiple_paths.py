"""Test a common action under critics trained on several historical policies."""

from .state_store import stage
import numpy as np
from . import trajectory as u
from protocol import dataset

v = u.u.load("ledger")
MODES = ("main", "majority", "mean", "from350", "from466", "from515", "rank", "initial")


def dp(risk, price, h, k):
    if k in (0, h):
        return int(k == h)
    return int(risk >= price[h - 1, k - 1])


def build(d, w, s):
    if s == "tr":
        data = dataset()
        data = data[data.person.isin(d.person.unique())].reset_index(drop=True)
        np.testing.assert_array_equal(data[["person", "idx"]].values, w[s + "_idx"])
        y = d.y.to_numpy()
        reward = np.c_[y, y * (data.lead.to_numpy() >= 2)]
    risk = w[s + "_ref"]
    act = w[s + "_nominal"].astype(int)
    price = w["anchor_price"]
    valid = np.zeros(len(d), bool)
    X = np.zeros((len(d), 7))
    Y = np.zeros((len(d), 2))
    ends = np.full(len(d), -1, int)
    for ix in d.groupby("person").indices.values():
        for t, j in enumerate(ix):
            h = len(ix) - t
            r = w[s + "_budget"][j]
            a = act[j]
            assert a == dp(risk[j], price, h, r)
            if not 0 < r < h:
                continue
            valid[j] = True
            cost = price[h - 1, r - 1]
            X[j] = [
                a,
                h / 42,
                r / h,
                1 / (h - r if a else r),
                cost,
                risk[j] - cost,
                w[s + "_head"][j] - risk[j],
            ]
            if s != "tr":
                continue
            k = r - (1 - a)
            for offset, l in enumerate(ix[t + 1 :], 1):
                pick = dp(risk[l], price, h - offset, k)
                if act[l] != pick:
                    assert k - pick == w[s + "_budget"][l] - act[l]
                    Y[j] = (1 - 2 * a) * (reward[j] - reward[l])
                    ends[j] = l
                    break
                k -= pick
            assert ends[j] > j
    z = np.c_[
        X,
        w[s + "_values"][:, :3],
        w[s + "_review"][:, :3],
        d.go_dev,
        d.go_var,
        d.go_diff,
        d.last_err,
        d.miss,
        d.history,
        d.level,
        d.slope,
        d.recent,
        d["shift"],
        d.variation,
        w[s + "_limit"],
        w[s + "_memory"],
    ]
    return z, Y, valid, ends


def train(tr, te, w):
    p = int(te.person.iat[0])
    for n, tag in [(515, "memory"), (516, "head")]:
        with stage(
            {350: "reference", 466: "combined", 515: "alignment", 516: "transfer"}[n]
        ) as z:
            for s, d, k in [("tr", tr, "ref"), ("te", te, "main")]:
                np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
                w[s + "_" + tag] = z["fit_" + s + "_memory"] if n == 515 else z[k]
                w[s + "_limit"] = v.memory(d, w, s)
    xt = build(tr, w, "tr")[0]
    test = build(te, w, "te")[0]
    with stage("deviation") as z:
        for s in ("tr", "te"):
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_515"] = z["fit_" + s + "_gain"]
    for n in (350, 466):
        with stage(
            {350: "reference", 466: "combined", 515: "alignment", 516: "transfer"}[n]
        ) as z:
            risk = z["ref"]
        assert risk.shape == w["tr_ref"].shape
        price = u.u.a.price_table(risk)
        act = np.zeros(len(tr))
        budget = np.zeros(len(tr), int)
        for ix in tr.groupby("person").indices.values():
            k = round(len(ix) * 0.2)
            for t, j in enumerate(ix):
                budget[j] = k
                a = dp(risk[j], price, len(ix) - t, k)
                act[j] = a
                k -= a
            assert k == 0
        alt = dict(w, tr_ref=risk, tr_budget=budget, tr_nominal=act, anchor_price=price)
        x, y, live, ends = build(tr, alt, "tr")
        w[f"pair_train{n}"] = np.c_[act, budget, ends, y]
        fit(w, x, y, live, xt, test, n)


def fit(w, x, y, live, xt, test, n):
    groups = w["tr_group"]
    out = np.zeros((len(x), 4))
    hold = []
    for i in range(3):
        val = groups == i
        m = ~val & live
        mu = x[m].mean(0)
        sd = x[m].std(0).clip(1e-7)
        z = lambda v: ((v - mu) / sd).clip(-3, 3)
        fits = []
        for seed in (509, 510):
            model = u.u.a.learn(z(x[m]), y[m], seed)
            for k, a in enumerate([mu, sd, *model]):
                w[f"{n}_model{i}_{seed}_{k}"] = a
            fits.append(u.u.a.predict(z(xt[val]), model))
            hold.append(u.u.a.predict(z(test), model))
        out[val] = np.c_[np.mean(fits, 0), np.std(fits, 0)]
    w[f"tr_{n}"] = out
    w[f"te_{n}"] = np.c_[np.mean(hold, 0), np.std(hold, 0)]


def route(d, w, s, name, budget):
    risk = w[s + "_ref"]
    nom = w[s + "_nominal"]
    if budget != 20:
        return w[s + ("_low" if budget == 10 else "_high")], None, risk
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(0.2 * len(ix))
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = int(nom[j])
            pick = a
            reason = 0
            margin = 0.0
            assert r == w[s + "_budget"][j]
            if k != r:
                pick = dp(risk[j], w["anchor_price"], h, k)
                reason = 2
            elif name not in ("parent", "initial", "rank") and 0 < r < h:
                gap = abs(risk[j] - w["anchor_price"][h - 1, r - 1])
                scores = []
                for n in (350, 466, 515):
                    mu, early, sd, sd2 = w[f"{s}_{n}"][j]
                    scores.append(min(mu - sd - gap, early - sd2))
                margin = {
                    "main": min(scores),
                    "majority": sorted(scores)[1],
                    "mean": sum(scores) / 3,
                    "from350": scores[0],
                    "from466": scores[1],
                    "from515": scores[2],
                }[name]
                lo, lf, _, hi, hf, _ = w[s + "_limit"][j]
                vote = (lf and lo != a) or (hf and hi != a)
                if vote and margin > 0:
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
