"""One extra early alert, one online cancellation from the nominal plan."""

from .state_store import stage
import numpy as np
from . import trajectory as u

prev = u.u.load("displacement")
src = prev.src
MODES = ("main", "first", "last", "raw", "nocheck", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        tr.person.nunique() == 23
        and "y" not in te
        and "lead" not in te
        and p not in set(tr.person)
    )
    with stage("displacement") as z:
        w = {}
        for s, d in [("tr", tr), ("te", te)]:
            for name in (
                "idx",
                "group",
                "score",
                "ref",
                "low",
                "high",
                "nominal",
                "budget",
            ):
                w[s + "_" + name] = z["fit_" + s + "_" + name]
            w["new_" + s + "_q"] = z["fit_new_" + s + "_q"]
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
        w["score_price"] = z["fit_score_price"]
    return w


def tables(w):
    for tag in ("score", "ref"):
        for budget, key in [(10, "low"), (20, "nominal"), (30, "high")]:
            table = np.ones((4, 14))
            for group in range(4):
                m = (w["tr_group"] != group) & (w["tr_" + key] > 0)
                risk = w["tr_" + tag][m]
                for k in range(1, 14):
                    table[group, k] = np.minimum(risk, table[group, k - 1]).mean()
            w[f"table_{tag}_{budget}"] = table


def route(d, w, s, name, budget):
    orig = w[s + "_" + {10: "low", 20: "nominal", 30: "high"}[budget]]
    if name in ("parent", "initial"):
        return orig, None, w[s + "_ref"]
    score = w[s + "_score"]
    if name == "rank":
        return orig, None, score
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    tag = "ref" if name == "raw" else "score"
    for ix in d.groupby("person").indices.values():
        k = b = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            table = w[f"table_{tag}_{budget}"][w[s + "_group"][j]]
            act = int(orig[j])
            pick = act
            m = 0.0
            if k == b and not act and k:
                q = w["new_" + s + "_q"][j, k]
                m = prev.margin(q, "instant")
                if name != "nocheck":
                    m = min(m, score[j] + q[2] - q[5] - table[b])
                pick = int(m > 0)
            elif k < b and act:
                cancel = (
                    b == 1
                    or name == "first"
                    or (name != "last" and w[s + "_" + tag][j] <= table[b - 1])
                )
                pick = int(not cancel)
            trace[j] = [k, h, pick, m > 0, score[j], b, m]
            out[j] = pick
            k -= pick
            b -= act
            assert 0 <= k < h and 0 <= b - k <= 1
        assert k == b == 0
    return out, trace, score
