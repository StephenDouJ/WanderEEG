"""Transfer scores of the deferral-only mean controller independently of its actions."""

from .state_store import stage
import numpy as np
from . import state as u

MODES = ("main", "rank", "defer", "act")


def route(d, w, split, name, budget):
    q = w[split + "_main"]
    risk = w[split + "_ref"]
    beh = w[split + "_beh"]
    eeg = w[split + "_eeg"]
    joint = np.where(beh * eeg > 0, 0.5 * (beh + eeg), 0.0)
    if name in ("main", "rank", "defer"):
        risk = w[split + "_distill"]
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
            switch = switch and w[split + "_value" + str(budget)][j, 0] > 0
            if name == "rank":
                switch = False
            if name == "defer":
                switch = switch and ref == 1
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
    p = int(te.person.iloc[0])
    source = u.load("deletion")
    w["init_price"] = u.a.price_table(w["tr_ref"])
    with stage("deletion") as z:
        for split, d in [("tr", tr), ("te", te)]:
            for level in (10, 20, 30):
                key = split + "_value" + str(level)
                w[key] = z["fit_" + key]
            actions, _, risk = source.route(d, w, split, "mean", 20)
            score = u.project(d, w, "teacher", risk, actions, split == "tr")
            if split == "te":
                np.testing.assert_allclose(score, z["mean"], atol=1e-12, rtol=0)
            w[split + "_distill"] = score
    return u.run(tr, te, ref, b, w, route, MODES)
