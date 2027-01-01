"""Pool risk estimates across alternative terminal decisions while keeping the reference actions."""

from .state_store import stage
import numpy as np
from . import trajectory as u

base = u.u.load("terminal")
src = base.src
MODES = ("main", "single", "cat", "guard", "upper", "lower", "rank", "initial")


def cache(tr, te):
    w = base.cache(tr, te)
    p = int(te.person.iat[0])
    for n, key in [(567, "single"), (570, "cat")]:
        with stage({567: "terminal", 570: "terminal_distribution"}[n]) as z:
            if n == 567:
                t = {
                    k[4:]: z[k]
                    for k in z.files
                    if k.startswith(
                        (
                            "fit_tr_",
                            "fit_te_",
                            "fit_net_tr",
                            "fit_net_te",
                            "fit_price_unrestricted",
                        )
                    )
                }
            for s, d, k in [("tr", tr, "ref"), ("te", te, "main")]:
                np.testing.assert_array_equal(z["fit_" + s + "_idx"], w[s + "_idx"])
                if n == 567:
                    act, _, raw = base.route(d, t, s, "unrestricted", 20)
                    w[s + "_single"] = src.project(
                        d, t, "unrestricted", raw, act, False
                    )
                    if s == "te":
                        np.testing.assert_allclose(
                            w[s + "_single"], z["unrestricted"], rtol=0, atol=1e-12
                        )
                else:
                    w[s + "_" + key] = z[k]
    return w


def risk(w, s, name):
    r = w[s + "_risk"]
    a = w[s + "_single"]
    b = w[s + "_cat"]
    return {
        "main": (a + b) / 2,
        "cat": b,
        "single": a,
        "guard": np.median([r, a, b], axis=0),
        "upper": np.maximum(a, b),
        "lower": np.minimum(a, b),
        "rank": r,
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
