"""Distill ranking from whole-horizon opportunity values without transferring the changed actions."""

from .state_store import stage
import numpy as np
from . import trajectory as u

source = u.u.load("downside")
src = source.src
MODES = ("main", "raw", "upper", "lower", "mix", "agreement", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        tr.person.nunique() == 23
        and p not in set(tr.person)
        and "y" not in te
        and "lead" not in te
    )
    with stage("downside") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        w = {}
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(old[s + "_idx"], np.c_[d.person, d.idx])
            for k in [
                "idx",
                "group",
                "ref",
                "rank",
                "a10",
                "a20",
                "a30",
                "b10",
                "b20",
                "b30",
            ]:
                w[s + "_" + k] = old[s + "_" + k]
            for m in ["expect", "wide", "worst"]:
                act, _, risk = source.route(d, old, s, m, 20)
                w[s + "_" + m] = src.project(d, old, m, risk, act, False)
                if s == "te":
                    np.testing.assert_allclose(w[s + "_" + m], z[m], atol=1e-12, rtol=0)
    return w


def risk(w, s, name):
    ref = w[s + "_rank"]
    a = w[s + "_expect"]
    b = w[s + "_wide"]
    return {
        "main": a,
        "raw": b,
        "mix": (a + b) / 2,
        "upper": np.maximum(a, b),
        "lower": np.minimum(a, b),
        "agreement": np.median([ref, a, w[s + "_worst"]], axis=0),
    }[name]


def route(d, w, s, name, budget):
    plan = w[s + "_a" + str(budget)]
    if name in ("initial", "parent"):
        return plan, None, w[s + "_ref"]
    score = risk(w, s, name)
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        h = np.arange(len(ix), 0, -1)
        b = w[s + "_b" + str(budget)][ix]
        ref = w[s + "_rank"][ix]
        trace[ix] = np.c_[
            b, h, plan[ix], np.zeros(len(ix)), ref, score[ix], score[ix] - ref
        ]
    return plan, trace, score


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    return src.run(tr, te, ref, b, w, route, MODES)
