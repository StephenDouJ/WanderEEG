"""Pair the two initial actions and let frozen combined control both continuations."""

from .state_store import stage
import numpy as np
from . import state as u

MODES = ("main", "free", "initial")


def context(d, w, split, budget):
    expert = w[split + "_expert" + str(budget)]
    q = w[split + "_main"]
    risk = w[split + "_ref"]
    records = []
    returns = []
    for ix in d.groupby("person").indices.values():
        left = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            k = left
            alt = int(expert[j])
            left -= alt
            if not (0 < k < h):
                continue
            default = u.at(q, j, k, h)
            alt = 1 - default
            records.append((j, k, alt, h, q[j, k]))
            if split == "tr":
                assert "y" in d
                x = k - default
                z = k - alt
                ret = int(d.y.iat[j]) * (alt - default)
                for l in ix[t + 1 :]:
                    left_h = int(ix[-1] - l + 1)
                    pick = u.at(q, l, x, left_h)
                    changed = u.at(q, l, z, left_h)
                    ret += int(d.y.iat[l]) * (changed - pick)
                    x -= pick
                    z -= changed
                    if x == z:
                        break
                assert x == z
                returns.append(ret)
        assert left == 0
    inputs = np.array(records, dtype=float).reshape(-1, 5)
    j, k, alt, h, g = inputs.T
    j = j.astype(int)
    x = np.c_[
        alt,
        k / h,
        h / 42,
        g,
        risk[j],
        d.history.values[j],
        d.last_err.values[j],
        d.miss.values[j],
        d.go_dev.values[j],
        d.go_diff.values[j],
        d.level.values[j],
        d.variation.values[j],
        d.slope.values[j],
    ]
    return j, x, np.asarray(returns)


def fit_switch(tr, te, w):
    for split, d in [("tr", tr), ("te", te)]:
        sets = [context(d, w, split, b) for b in (10, 20, 30)]
        if split == "tr":
            x = np.vstack([v[1] for v in sets])
            r = np.concatenate([v[2] for v in sets])
            w["mu"] = x.mean(0)
            w["sd"] = x.std(0).clip(1e-7)
            net = u.a.learn(
                ((x - w["mu"]) / w["sd"]).clip(-3, 3),
                np.c_[r.clip(0), (-r).clip(0)],
                469,
            )
            for i, v in enumerate(net):
                w["net" + str(i)] = v
            w["training_counts"] = np.array(
                [(r > 0).sum(), (r == 0).sum(), (r < 0).sum()]
            )
        for budget, (j, x, _) in zip((10, 20, 30), sets):
            adv = np.zeros(len(d))
            a, b = u.a.predict(((x - w["mu"]) / w["sd"]).clip(-3, 3), net).T
            adv[j] = a - b
            w[split + "_gain" + str(budget)] = adv


def route(d, w, split, name, budget):
    q = w[split + "_main"]
    risk = w[split + "_ref"]
    expert = w[split + "_expert" + str(budget)]
    adv = w[split + "_gain" + str(budget)]
    acts = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * budget / 100)
        active = budget == 10 and name != "parent"
        for t, j in enumerate(ix):
            h = len(ix) - t
            ref = u.at(q, j, k, h)
            alt = int(expert[j])
            switch = (
                k == r
                and adv[j] > 0
                and (name == "free" or (name == "main" and ref != alt))
            )
            action = alt if active else (1 - ref if switch else ref)
            assert 0 <= k - action < h
            acts[j] = action
            trace[j] = [k, h, action, action != ref, risk[j], r, adv[j]]
            k -= action
            r -= alt
        assert k == r == 0
    return acts, trace, risk


def candidate(tr, te, ref, b):
    w = u.inputs(tr, te, ref)
    p = int(te.person.iloc[0])
    with stage("interruption") as z:
        weights = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
    for key, d, s in [("tr", tr, ref), ("te", te, b)]:
        for budget in (10, 20, 30):
            w[key + "_expert" + str(budget)] = u.M.parent.roll(d, s, weights, budget)[
                "main"
            ][0]
    fit_switch(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
