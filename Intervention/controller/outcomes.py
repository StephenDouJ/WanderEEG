"""Selective policy correction by memberwise option advantages."""

from .state_store import stage
import numpy as np
from . import trajectory as u

base = u.u.load("temporal")
src = base.src
B = base.B
MODES = (
    "main",
    "groups",
    "seeds",
    "lower",
    "first",
    "early",
    "late",
    "rank",
    "initial",
)


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        p not in set(tr.person)
        and tr.person.nunique() == 23
        and "y" not in te
        and "lead" not in te
    )
    with stage("temporal") as z:
        w = {k[4:]: z[k] for k in z.files if k.startswith(("fit_tr_", "fit_te_"))}
    for s, d in [("tr", tr), ("te", te)]:
        np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
    return w


def train(tr, te, w):
    w["freeprice"] = src.a.price_table(w["tr_q"][:, :, 0].mean(1))
    for b in B:
        plan = w["tr_a" + str(b)]
        act = route(tr, w, "tr", "main", b)[0]
        w["oofgain" + str(b)] = np.array(
            [
                [p, np.sum(act[i] != plan[i]), (act[i] - plan[i]) @ tr.y.values[i]]
                for p, i in tr.groupby("person").indices.items()
            ]
        )


def propose(w, s, j, budget, a, name):
    q = w[s + "_q"][j]
    t = 2 + 4 * (budget // 10 - 1) + 2 * (1 - a)
    diff = (q[:, :2] - q[:, t : t + 2]) * (1 - 2 * a)
    if name == "lower":
        return min(diff.mean(0) - diff.std(0))
    if name == "groups":
        return diff.reshape(-1, 2, 2).mean(1).min()
    if name == "seeds":
        return diff.reshape(-1, 2, 2).mean(0).min()
    return diff.min()


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    rank = w[s + "_rank"]
    if name in ("parent", "initial"):
        return plan, None, w[s + "_ref"]
    if name == "rank":
        return plan, None, rank
    raw = w[s + "_q"][:, :, 0].mean(1)
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        used = False
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = pick = int(plan[j])
            margin = 0.0
            b = w[s + "_b" + tag][j]
            if name == "free":
                pick = int(k > 0 and (k == h or raw[j] >= w["freeprice"][h - 1, k - 1]))
            elif k == b:
                if (
                    0 < k < h
                    and not (used and name == "first")
                    and not (a and name == "early" or not a and name == "late")
                ):
                    margin = propose(w, s, j, budget, a, name)
                    if margin > 0:
                        pick = 1 - a
                        used = True
            elif k < b and a:
                pick = 0
            elif k > b and not a:
                pick = 1
            trace[j] = [k, h, pick, pick != a, raw[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h and (name == "free" or abs(k - b + a) <= 1)
        assert k == 0
    return out, trace, raw if name == "free" else rank


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
