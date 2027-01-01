"""Compare the same current decision to agreeing high- and low-budget policies."""

from .state_store import stage
import numpy as np
from . import state as u

src = u.load("stress")
MODES = ("main", "early", "late", "initial")


def route(d, w, split, name, budget):
    if name == "parent" or budget != 20:
        return src.route(d, w, split, "parent" if name == "parent" else "main", budget)
    risk = w[split + "_score481"]
    q = w[split + "_main"]
    nominal = w[split + "_expert20"]
    low = w[split + "_low"]
    high = w[split + "_high"]
    vote = np.minimum.reduce(
        [w[split + "_" + key + "20"] for key in ["old", "adv", "stress"]]
    )
    acts = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * 0.2)
        for step, j in enumerate(ix):
            h = len(ix) - step
            current = u.at(q, j, k, h)
            allow = (current == 0 and low[j] and name in ("early", "main")) or (
                current == 1 and not high[j] and name in ("late", "main")
            )
            change = bool(allow and k == r and 0 < k < h and low[j] == high[j])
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
    with stage("parallel") as z:
        w["tr_score481"] = z["ref"]
        w["te_score481"] = z["main"]
    return u.run(tr, te, ref, b, w, route, MODES)
