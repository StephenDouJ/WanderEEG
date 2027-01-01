"""Replay the learned cancellation policy when estimating the return from a loan."""

from .state_store import stage
import numpy as np
from protocol import dataset
from . import trajectory as u

cancel = u.u.load("cancellation")
teacher = cancel.teacher
MODES = ("main", "new", "prior", "either", "noprice", "rank", "initial")


def train(tr, te, w):
    p = int(te.person.iat[0])
    with stage("cancellation") as z:
        for s in ("tr", "te"):
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            for key in ("limit", "memory", "head", "350", "466", "515", "rank", "stop"):
                w[s + "_" + key] = z["fit_" + s + "_" + key]
        w["init_price"] = u.u.a.price_table(w["tr_ref"])
        for s, d in [("tr", tr), ("te", te)]:
            act, _, val = cancel.route(d, w, s, "either", 20)
            w[s + "_teacher"] = u.u.project(d, w, "rerank", val, act, s == "tr")
        np.testing.assert_allclose(w["te_teacher"], z["either"], atol=1.0e-12, rtol=0)
    x = teacher.build(tr, w, "tr")[0]
    test = teacher.build(te, w, "te")[0]
    data = dataset()
    t = data[data.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(t[["person", "idx"]].values, w["tr_idx"])
    e = tr.y.to_numpy()
    reward = np.c_[e, e * (t.lead.to_numpy() >= 2)]
    y = np.zeros_like(reward, dtype=float)
    live = np.zeros(len(tr), bool)
    ends = np.full(len(tr), -1)
    for ix in tr.groupby("person").indices.values():
        for t, j in enumerate(ix):
            if w["tr_nominal"][j] or not w["tr_budget"][j]:
                continue
            for l in ix[t + 1 :]:
                if not w["tr_nominal"][l]:
                    continue
                mu, early, sd, sd2 = w["tr_stop"][l]
                if w["tr_budget"][l] == 1 or min(mu - sd, early - sd2) > 0:
                    y[j] = reward[j] - reward[l]
                    ends[j] = l
                    live[j] = True
                    break
            assert ends[j] > j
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
    w["tr_new"] = out
    w["te_new"] = np.c_[np.mean(hold, 0), np.std(hold, 0)]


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
                if r == 1 or margin > 0:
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
                old = gain(466)
                both = max(old, gain(350))
                new = gain("new")
                margin = {
                    "main": min(both, new),
                    "new": new,
                    "prior": old,
                    "either": both,
                    "noprice": min(both, new + gap),
                }[name]
                if margin > 0 and ((lo and lf) or (hi and hf)):
                    pick = 1
                    reason = 1
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, reason == 1, risk[j], r, margin]
            out[j] = pick
            k -= pick
            r -= a
        assert k == r == 0
    return out, trace, risk if name in ("parent", "initial") else w[s + "_teacher"]


def candidate(tr, te, ref, b):
    w = u.cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
