"""Require a positive predicted exchange value under a higher-reliability reference population."""

from .state_store import stage
import numpy as np
from . import state as u
from model.common import source

agent = u.load("action_pair")
MODES = ("main", "stress", "original", "initial")


def history(d, actions, prior):
    rows = np.zeros((len(d), 6))
    for p, ix in d.groupby("person").indices.items():
        go, bad, rt = source(p)
        observed = np.zeros(2)
        events = observed.copy()
        for t, j in enumerate(ix):
            if t:
                prev = ix[t - 1]
                start = d.idx.iat[prev]
                assert start + 9 <= d.idx.iat[j]
                y = bad[start : start + 9][~go[start : start + 9]].item()
                a = int(actions[prev])
                events[a] += y
                observed[a] += 1
            post = (events + 4 * prior) / (observed + 4)
            shift = (post[1] - post[0]) - (prior[1] - prior[0])
            rows[j] = [*post, shift, *np.log1p(observed), float(np.all(observed > 0))]
    return rows


def batches(d, w, split):
    records = []
    for bgt in (10, 20, 30):
        act = np.zeros(len(d))
        for ix in d.groupby("person").indices.values():
            k = round(len(ix) * bgt / 100)
            for t, j in enumerate(ix):
                action = u.at(w[split + "_main"], j, k, len(ix) - t)
                act[j] = action
                k -= action
            assert k == 0
        tag = str(bgt)
        w[split + "_expert" + tag] = act
        if split == "tr":
            w["prior" + tag] = np.array(
                [d.y.to_numpy()[act == i].mean() for i in (0, 1)]
            )
        H = history(d, act, w["prior" + tag])
        w[split + "_history" + tag] = H
        j, x, y = agent.context(d, w, split, bgt)
        records.append((j, np.c_[x, H[j]], y))
    return records


def fit(tr, te, w):
    for s, d in [("tr", tr), ("te", te)]:
        steps = batches(d, w, s)
        if s == "tr":
            X = np.vstack([x for _, x, y in steps])
            y = np.concatenate([y for _, x, y in steps])
            mu = w["mu"] = X.mean(0)
            sd = w["sd"] = X.std(0).clip(1.0e-7)
            net = u.a.learn(
                ((X - mu) / sd).clip(-3, 3), np.c_[y.clip(0), (-y).clip(0)], 479
            )
            for k, v in enumerate(net):
                w["w" + str(k)] = v
            duplicate = []
            for bgt, (j, _, _) in zip([10, 20, 30], steps):
                action = w[s + "_expert" + str(bgt)]
                outcome = d.y.to_numpy()
                marks = []
                for ix in d.groupby("person").indices.values():
                    y0 = outcome[ix]
                    a0 = action[ix].astype(bool)
                    marks.append(y0[a0].mean() - y0[~a0].mean())
                chosen = d.person.unique()[np.array(marks) > np.median(marks)]
                duplicate.append(np.isin(d.person.values[j], chosen))
            hi = np.concatenate(duplicate)
            extra = np.vstack([X, X[hi]])
            labels = np.r_[y, y[hi]]
            second = u.a.learn(
                ((extra - mu) / sd).clip(-3, 3),
                np.c_[labels.clip(0), (-labels).clip(0)],
                479,
            )
            for k, v in enumerate(second):
                w["robust" + str(k)] = v
        for bgt, (j, x, _) in zip([10, 20, 30], steps):
            g2, l2 = u.a.predict(((x - mu) / sd).clip(-3, 3), second).T
            values = np.zeros(len(d))
            values[j] = g2 - l2
            w[s + "_stress" + str(bgt)] = values
            g, l = u.a.predict(((x - mu) / sd).clip(-3, 3), net).T
            values = np.zeros(len(d))
            values[j] = g - l
            w[s + "_adv" + str(bgt)] = values
    with stage("response") as f:
        for s in ["tr", "te"]:
            np.testing.assert_array_equal(w[s + "_idx"], f["fit_" + s + "_idx"])
            for bgt in ("10", "20", "30"):
                np.testing.assert_array_equal(
                    w[s + "_expert" + bgt], f["fit_" + s + "_expert" + bgt]
                )
                w[s + "_old" + bgt] = f["fit_" + s + "plain" + bgt]


def route(d, w, split, name, budget):
    q = w[split + "_main"]
    tag = str(budget)
    risk = w[split + "_ref"] if name == "parent" else w[split + "_rank479"]
    nominal = w[split + "_expert" + tag]
    histo = w[split + "_history" + tag]
    adv = w[split + "_adv" + tag]
    baseline = w[split + "_old" + tag]
    acts = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * budget / 100)
        for step, j in enumerate(ix):
            h = len(ix) - step
            current = u.at(q, j, k, h)
            chosen = current
            if name != "parent":
                if budget == 10:
                    chosen = int(w[split + "_low"][j])
                elif k == r and baseline[j] > 0 and name != "initial":
                    positive = w[split + "_stress" + tag][j] > 0
                    if (positive or name == "original") and (
                        adv[j] > 0 or name == "stress"
                    ):
                        chosen = 1 - current
            assert 0 <= k - chosen < h
            acts[j] = chosen
            trace[j] = [k, h, chosen, chosen != current, risk[j], r, adv[j]]
            k -= chosen
            r -= int(nominal[j])
        assert k == r == 0
    return acts, trace, risk


def candidate(tr, te, ref, b):
    w = u.inputs(tr, te, ref)
    p = int(te.person.iloc[0])
    with stage("delay_score") as z:
        for split in ("tr", "te"):
            np.testing.assert_array_equal(w[split + "_idx"], z["fit_" + split + "_idx"])
            w[split + "_distill"] = z["fit_" + split + "_distill"]
            w[split + "_low"] = z["fit_" + split + "_expert10"]
    fit(tr, te, w)
    prev = u.load("reliability")
    w["init_price"] = u.a.price_table(w["tr_ref"])
    with stage("reliability") as check:
        for split, d in [("tr", tr), ("te", te)]:
            action, _, risk = prev.route(d, w, split, "single", 20)
            score = u.project(d, w, "teacher", risk, action, split == "tr")
            if split == "te":
                np.testing.assert_allclose(score, check["single"], atol=1e-12, rtol=0)
            w[split + "_rank479"] = score
    return u.run(tr, te, ref, b, w, route, MODES)
