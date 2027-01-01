"""Cross-fitted returns for a deviation paired to a future settlement on the reserve_price path."""

import numpy as np
from . import path as u
from protocol import dataset

MODES = ("main", "timeless", "early", "late", "initial")


def examples(d, w, s):
    nominal = w[s + "_nominal"].astype(int)
    risk = w[s + "_ref"]
    group = w[s + "_group"]
    if s == "tr":
        data = dataset()
        data = data[data.person.isin(d.person.unique())].reset_index(drop=True)
        np.testing.assert_array_equal(data[["person", "idx"]].values, w[s + "_idx"])
        y = d.y.to_numpy()
        timely = y * (data.lead.to_numpy() >= 2)
    valid = np.zeros(len(d), bool)
    X = np.zeros((len(d), 7))
    Y = np.zeros((len(d), 2))
    ends = np.full(len(d), -1, int)
    for ix in d.groupby("person").indices.values():
        for t, j in enumerate(ix):
            h = len(ix) - t
            r = w[s + "_budget"][j]
            if not 0 < r < h:
                continue
            valid[j] = True
            a = nominal[j]
            end = h - r if a else r
            table = w[("buy" if a else "sell") + str(group[j])]
            cost = w["anchor_price"][h - 1, r - 1]
            X[j] = [a, h / 42, r / h, 1 / end, cost, risk[j] - cost, table[end - 1, 0]]
            if s != "tr":
                continue
            # One isolated alternative: the next opposite action clearing the price.
            for l in ix[t + 1 :]:
                if nominal[l] == a:
                    continue
                end -= 1
                if not end or (risk[l] if a else 1 - risk[l]) >= table[end, 0]:
                    Y[j] = (1 - 2 * a) * np.array([y[j] - y[l], timely[j] - timely[l]])
                    ends[j] = l
                    break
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
    ]
    return z, Y, valid, ends


def train(tr, te, w):
    u.tables(tr, w)
    x, y, live, ends = examples(tr, w, "tr")
    test = examples(te, w, "te")[0]
    w["pair_train"] = np.c_[ends, y]
    out = np.zeros((len(tr), 4))
    hold = []
    for i in range(3):
        v = w["tr_group"] == i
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
    w["tr_gain"] = out
    w["te_gain"] = np.c_[np.mean(hold, 0), np.std(hold, 0)]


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
            if name not in ("parent", "initial"):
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
                elif 0 < r < h:
                    mu, early, sd, sd2 = w[s + "_gain"][j]
                    margin = mu - sd - abs(risk[j] - w["anchor_price"][h - 1, r - 1])
                    good = early >= sd2 or name == "timeless"
                    allowed = (name != "early" or not a) and (name != "late" or a)
                    if allowed and margin > 0 and good:
                        pick = 1 - a
                        reason = 1
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, reason == 1, risk[j], r, margin]
            out[j] = pick
            k -= pick
            r -= a
        assert k == r == 0
    return out, trace, risk


def candidate(tr, te, ref, b):
    w = u.cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
