"""Retain policy loss_gate, transport training-fold scores from option critics."""

from .state_store import stage
import numpy as np
from . import trajectory as u

src = u.u.load("forced")
MODES = ("main", "recent", "mean", "down", "up", "free", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        p not in set(tr.person)
        and tr.person.nunique() == 23
        and "y" not in te
        and "lead" not in te
    )
    w = {}
    with stage("attainable") as z:
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            for tag in ("idx", "a10", "a20", "a30", "ref", "rank"):
                w[s + "_" + tag] = z["fit_" + s + "_" + tag]
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
            w[s + "_recent"] = z[key]
            w[s + "_mean"] = (w[s + "_recent"] + w[s + "_rank"]) / 2
    w["freeprice"] = src.a.price_table(w["tr_mean"])
    return w


def route(d, w, s, name, budget):
    plan = w[s + "_a" + str(budget)]
    start = w[s + "_ref"]
    one = w[s + "_rank"]
    two = w[s + "_recent"]
    if name in ("parent", "initial"):
        return plan, None, start
    risk = {
        "main": one,
        "recent": two,
        "mean": w[s + "_mean"],
        "free": w[s + "_mean"],
        "down": np.minimum(start, np.maximum(one, two)),
        "up": np.maximum(start, np.minimum(one, two)),
    }[name]
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            act = int(plan[j])
            if name == "free":
                act = int(k > 0 and (h == k or risk[j] >= w["freeprice"][h - 1, k - 1]))
            trace[j] = [
                k,
                h,
                act,
                act != plan[j],
                start[j],
                risk[j],
                risk[j] - start[j],
            ]
            out[j] = act
            k -= act
            assert 0 <= k < h
        assert k == 0
    return out, trace, risk


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    return src.run(tr, te, ref, b, w, route, MODES)
