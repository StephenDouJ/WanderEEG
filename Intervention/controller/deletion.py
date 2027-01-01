"""Restrict a deferral by return dispersion under deletion of training participants."""

from .state_store import stage
import numpy as np
from . import state as u

MODES = ("main", "mean", "both", "late")


def route(d, w, split, name, budget):
    q = w[split + "_main"]
    risk = w[split + "_ref"]
    beh = w[split + "_beh"]
    eeg = w[split + "_eeg"]
    joint = np.where(beh * eeg > 0, 0.5 * (beh + eeg), 0.0)
    if name == "rank":
        risk = risk + joint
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
            evidence = (beh[j] + eeg[j]) / 2 if name == "average" else joint[j]
            switch = (
                k == r
                and adv[j] > 0
                and evidence * (1 - 2 * ref) > 0
                and name not in ("initial", "parent")
            )
            if name != "both":
                switch = switch and ref == 1
            mean, sd = w[split + "_value" + str(budget)][j]
            if name in ("main", "both"):
                switch = switch and mean > sd
            if name == "mean":
                switch = switch and mean > 0
            action = alt if active else (1 - ref if switch else ref)
            assert 0 <= k - action < h
            acts[j] = action
            trace[j] = [k, h, action, action != ref, risk[j], r, adv[j]]
            k -= action
            r -= alt
        assert k == r == 0
    return acts, trace, risk


def cache(tr, te, ref):
    w = u.inputs(tr, te, ref)
    p = int(te.person.iloc[0])
    for n, key in [(470, "critics"), (471, "beh"), (472, "eeg")]:
        with stage({470: "action_pair", 471: "rank_pair", 472: "evoked"}[n]) as z:
            for split in ["tr", "te"]:
                np.testing.assert_array_equal(
                    z["fit_" + split + "_idx"], w[split + "_idx"]
                )
                if key == "critics":
                    for b in (10, 20, 30):
                        for category in ["expert", "gain"]:
                            field = split + "_" + category + str(b)
                            w[field] = z["fit_" + field]
                else:
                    w[split + "_" + key] = z["fit_" + split + "_adjust"]
    return w


def candidate(tr, te, ref, b):
    w = cache(tr, te, ref)
    mod = u.load("action_pair")
    groups = np.array_split(
        np.random.default_rng(475).permutation(tr.person.unique()), 3
    )
    budgets = [10, 20, 30]
    records = [mod.context(tr, w, "tr", level) for level in budgets]
    X = np.vstack([v[1] for v in records])
    ids = tr.person.to_numpy()[np.concatenate([v[0] for v in records])]
    r = np.concatenate([v[2] for v in records])
    y = np.c_[r.clip(0), (-r).clip(0)]
    heads = []
    for l, held in enumerate(groups):
        keep = ~np.isin(ids, held)
        mu = X[keep].mean(0)
        sd = X[keep].std(0).clip(1e-7)
        head = u.a.learn(((X[keep] - mu) / sd).clip(-3, 3), y[keep], 470)
        for i, v in enumerate([mu, sd, *head]):
            w[f"g{l}_{i}"] = v
        heads.append((mu, sd, head))
    for split, d in [("tr", tr), ("te", te)]:
        for level in budgets:
            j, x, _ = mod.context(d, w, split, level)
            out = np.zeros((len(d), 2))
            v = []
            for mu, sd, head in heads:
                g, l = u.a.predict(((x - mu) / sd).clip(-3, 3), head).T
                v.append(g - l)
            out[j] = np.c_[np.mean(v, 0), np.std(v, 0)]
            w[split + "_value" + str(level)] = out
    return u.run(tr, te, ref, b, w, route, MODES)
