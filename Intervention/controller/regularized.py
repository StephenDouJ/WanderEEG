"""Regularize advances by disagreement between budget-conditioned marginal critics."""

from .state_store import stage
import numpy as np
from . import state as u

src = u.load("stress")
MODES = ("main", "unpenalized", "late", "initial")


def paired(d, w, split, small, big):
    record = []
    out = []
    q = w[split + "_main"]
    for ix in d.groupby("person").indices.values():
        a0 = round(small * len(ix) / 100)
        a1 = round(big * len(ix) / 100)

        def value(t, j, k, take):
            x = k - take
            y = k - (1 - take)
            gain = (1 - 2 * take) * d.y.iat[j]
            for t2 in range(t + 1, len(ix)):
                l = ix[t2]
                h2 = len(ix) - t2
                ax = u.at(q, l, x, h2)
                ay = u.at(q, l, y, h2)
                gain += (ay - ax) * d.y.iat[l]
                x -= ax
                y -= ay
                if x == y:
                    break
            assert x == y
            return gain

        for t, j in enumerate(ix):
            h = len(ix) - t
            a = u.at(q, j, a0, h)
            b = u.at(q, j, a1, h)
            if a == b and 0 < a0 < h and 0 < a1 < h:
                record.append(
                    [
                        j,
                        a,
                        h / 42,
                        a0 / h,
                        a1 / h,
                        (a1 - a0) / h,
                        q[j, a0],
                        q[j, a1],
                        w[split + "_ref"][j],
                    ]
                )
                if split == "tr":
                    va = value(t, j, a0, a)
                    vb = value(t, j, a1, b)
                    out.append([vb, va - vb])
            a0 -= a
            a1 -= b
    rows = np.array(record).reshape(-1, 9)
    ix = rows[:, 0].astype(int)
    X = np.c_[
        rows[:, 1:],
        w[split + "_history" + str(small)][ix],
        w[split + "_history" + str(big)][ix],
        d.go_dev.values[ix],
        d.level.values[ix],
        d.slope.values[ix],
        d.last_err.values[ix],
    ]
    return ix, X, np.array(out).reshape(-1, 2)


def fit_pairs(tr, te, w):
    train = [paired(tr, w, "tr", b, b + 10) for b in [10, 20]]
    x = train[1][1]
    y = train[1][2]
    mu = w["mu484"] = x.mean(0)
    scale = w["sd484"] = x.std(0).clip(1e-7)
    head = u.a.learn(((x - mu) / scale).clip(-3, 3), y, 484)
    for l, v in enumerate(head):
        w["head484_" + str(l)] = v
    for mode, d, r in [("tr", tr, train[1]), ("te", te, paired(te, w, "te", 20, 30))]:
        j, x, _ = r
        values = np.zeros((len(d), 2))
        values[j] = u.a.predict(((x - mu) / scale).clip(-3, 3), head)
        w[mode + "_paired"] = values


def route(d, w, split, name, budget):
    if name == "parent" or budget != 20:
        return src.route(d, w, split, "parent" if name == "parent" else "main", budget)
    risk = w[split + "_rank484"]
    q = w[split + "_main"]
    nominal = w[split + "_expert20"]
    high = w[split + "_high"]
    price = w["init_price"]
    vote = np.minimum.reduce(
        [w[split + "_" + key + "30"] for key in ["old", "adv", "stress"]]
    )
    acts = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * 0.2)
        wide = round(0.30 * len(ix))
        virtual = wide
        for step, j in enumerate(ix):
            h = len(ix) - step
            current = u.at(q, j, k, h)
            recommended = int(high[j])
            change = False
            if k == r and 0 < k < h and 0 < wide < h and name != "initial":
                override = u.at(q, j, wide, h) != recommended
                highadv, delta = w[split + "_paired"][j]
                matched = wide == virtual
                common = w[split + "_common"][j].sum()
                predicted = common
                if recommended == 1:
                    single = highadv + delta
                    predicted = min(common, single)
                    if name == "main":
                        predicted -= abs(single - common)
                    if name == "late":
                        predicted = 0.0
                change = (
                    matched and override and recommended != current and predicted > 0
                )
            virtual -= u.at(q, j, virtual, h)
            wide -= recommended
            picked = 1 - current if change else current
            assert 0 <= k - picked < h
            acts[j] = picked
            trace[j] = [k, h, picked, change, risk[j], r, vote[j]]
            k -= picked
            r -= int(nominal[j])
        assert k == r == 0
    return acts, trace, risk


def candidate(tr, te, ref, b):
    p = int(te.person.iloc[0])
    with stage("stress") as z:
        w = {k[4:]: z[k] for k in z.files if k.startswith(("fit_tr_", "fit_te_"))}
    for split, d in [("tr", tr), ("te", te)]:
        np.testing.assert_array_equal(w[split + "_idx"], np.c_[d.person, d.idx])
        w[split + "_high"] = src.route(d, w, split, "main", 30)[0]
    with stage("agreement") as z:
        w["tr_score482"] = z["ref"]
        w["te_score482"] = z["main"]
    with stage("common_margin") as z:
        for split in ["tr", "te"]:
            w[split + "_common"] = z["fit_" + split + "_paired"]
    prev = u.load("common_margin")
    w["init_price"] = u.a.price_table(w["tr_ref"])
    with stage("common_margin") as z:
        for split, d in [("tr", tr), ("te", te)]:
            w[split + "_paired"] = w[split + "_common"]
            act, _, raw = prev.route(d, w, split, "late", 20)
            out = u.project(d, w, "rank484", raw, act, split == "tr")
            if split == "te":
                np.testing.assert_allclose(out, z["late"], atol=1e-12, rtol=0)
            w[split + "_rank484"] = out
    fit_pairs(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
