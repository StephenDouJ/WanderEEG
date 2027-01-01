"""Learn the opportunity cost of cancelling one old alert after a new warning."""

from .state_store import stage
import numpy as np
from protocol import dataset
from . import trajectory as u

teacher = u.u.load("multiple_paths")
MODES = ("main", "prior", "either", "price", "dp", "rank", "initial")


def features(d, w, s):
    x = teacher.build(d, w, s)[0]
    r = w[s + "_budget"]
    a = w[s + "_nominal"].astype(int)
    risk = w[s + "_ref"]
    z = np.zeros((len(d), 5))
    for j in np.flatnonzero(a):
        value = 1 - risk[j]
        threshold = w["sell" + str(w[s + "_group"][j])][r[j] - 1, 0]
        z[j] = [r[j] / 8, value, value - threshold, threshold, 1 / r[j]]
    return np.c_[x, z]


def train(tr, te, w):
    p = int(te.person.iat[0])
    u.tables(tr, w)
    with stage("multiple_paths") as z:
        for s in ("tr", "te"):
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            for key in ("limit", "memory", "head", "350", "466", "515"):
                w[s + "_" + key] = z["fit_" + s + "_" + key]
        w["init_price"] = u.u.a.price_table(w["tr_ref"])
        for s, d in [("tr", tr), ("te", te)]:
            act, _, val = teacher.route(d, w, s, "from466", 20)
            w[s + "_rank"] = u.u.project(d, w, "rerank", val, act, s == "tr")
        np.testing.assert_allclose(w["te_rank"], z["from466"], atol=1e-12, rtol=0)
    x = features(tr, w, "tr")
    test = features(te, w, "te")
    data = dataset()
    t = data[data.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(t[["person", "idx"]].values, w["tr_idx"])
    e = tr.y.to_numpy()
    reward = np.c_[e, e * (t.lead.to_numpy() >= 2)]
    y = np.zeros_like(reward, dtype=float)
    live = np.zeros(len(tr), bool)
    ends = np.full(len(tr), -1)
    for ix in tr.groupby("person").indices.values():
        alerts = ix[w["tr_nominal"][ix] > 0]
        for i, j in enumerate(alerts[:-1]):
            for l in alerts[i + 1 :]:
                if x[l, -3] >= 0 or w["tr_budget"][l] == 1:
                    break
            y[j] = reward[l] - reward[j]
            ends[j] = l
            live[j] = True
    w["pair_train"] = np.c_[ends, y]
    groups = w["tr_group"]
    out = np.zeros((len(tr), 4))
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
                w[f"model{i}_{seed}_{k}"] = a
            fits.append(u.u.a.predict(z(x[val]), model))
            hold.append(u.u.a.predict(z(test), model))
        out[val] = np.c_[np.mean(fits, 0), np.std(fits, 0)]
    w["tr_stop"] = out
    w["te_stop"] = np.c_[np.mean(hold, 0), np.std(hold, 0)]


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
            margin = 0.0
            assert r == w[s + "_budget"][j] and r - k in (0, 1)
            if k < r and a:
                mu, early, sd, sd2 = w[s + "_stop"][j]
                margin = min(mu - sd, early - sd2)
                if name == "price":
                    margin = 1 - risk[j] - w["sell" + g][r - 1, 0]
                if name == "dp":
                    pick = teacher.dp(risk[j], w["anchor_price"], h, k)
                elif r == 1 or margin > 0:
                    pick = 0
                reason = 2
            elif (
                k == r
                and not a
                and 0 < r < h
                and name not in ("initial", "parent", "rank")
            ):
                gap = abs(risk[j] - w["anchor_price"][h - 1, r - 1])

                def gain(n):
                    mu, early, sd, sd2 = w[f"{s}_{n}"][j]
                    return min(mu - sd - gap, early - sd2)

                lo, lf, _, hi, hf, _ = w[s + "_limit"][j]
                margin = gain(466)
                if name == "prior":
                    margin = gain(350)
                if name == "either":
                    margin = max(margin, gain(350))
                if margin > 0 and ((lo and lf) or (hi and hf)):
                    pick = 1
                    reason = 1
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, reason == 1, risk[j], r, margin]
            out[j] = pick
            k -= pick
            r -= a
        assert k == r == 0
    return out, trace, risk if name in ("parent", "initial") else w[s + "_rank"]


def candidate(tr, te, ref, b):
    w = u.cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
