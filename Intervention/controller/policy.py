"""One-sided initiation under full continuation Q and the transferred ranking."""

from .state_store import stage
import numpy as np
from . import trajectory as u

prior = u.u.load("horizon")
src = prior.src
B = prior.B
MODES = ("main", "wide", "late", "one", "raw", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        p not in set(tr.person)
        and tr.person.nunique() == 23
        and "y" not in te
        and "lead" not in te
    )
    with stage("horizon") as z:
        w = {
            k[4:]: z[k]
            for k in z.files
            if k.startswith(("fit_tr_", "fit_te_", "fit_cost"))
        }
    for s, d in [("tr", tr), ("te", te)]:
        np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
    return w


def fit(tr, te, w):
    for s in ["tr", "te"]:
        i, z, k, pick = w[s + "_map"].T
        desc = w[s + "_desc"]
        cand = w[s + "_lookup"][i, 2, :]
        dist = np.abs(desc[cand, 3] - desc[:, 3, None])
        ok = (cand >= 0) & (desc[cand, 1] == desc[:, 1, None])
        near = np.where(ok, dist, np.inf).argmin(1)
        match = cand[np.arange(len(i)), near]
        same = (z == 2) | ~ok.any(1)
        match[same] = np.where(same)[0]
        assert np.min(match) >= 0 and np.array_equal(i, i[match])
        w[s + "_match"] = match
        price = np.abs(desc[match, 3] - desc[:, 3])
        q = w[s + "_q"]
        direct = (1 - 2 * pick[:, None]) * (desc[:, 4:5] + q[:, :2]) - q[:, 2:]
        wider = (1 - 2 * pick[:, None]) * (desc[:, 4:5] + q[match, :2]) - q[match, 2:]
        w[s + "_margin"] = np.c_[direct, wider, price]
    with stage("ranking") as z:
        for s, key in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank"] = z[key]


def proposal(w, s, row, name):
    return w[s + "_margin"][row, 2:4].min()


def train(tr, te, w):
    fit(tr, te, w)
    for b in B:
        plan = w["tr_a" + str(b)]
        act = route(tr, w, "tr", "main", b)[0]
        w["oofgain" + str(b)] = np.array(
            [
                [p, np.sum(act[i] != plan[i]), (act[i] - plan[i]) @ tr.y.values[i]]
                for p, i in tr.groupby("person").indices.items()
            ]
        )


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    rank = w[s + "_rank"]
    if name in ("parent", "initial"):
        return plan, None, w[s + "_ref"]
    if name == "rank":
        return plan, None, rank
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            b = w[s + "_b" + tag][j]
            margin = 0.0
            pick = int(k == h)
            if 0 < k < h:
                row = w[s + "_lookup"][j, budget // 10 - 1, k]
                assert row >= 0
                pick = w[s + "_map"][row, 3]
                margin = proposal(w, s, row, name)
                if margin > 0:
                    pick = 1 - pick
                if k == b and name != "wide":
                    if (name == "late" and not plan[j]) or (name != "late" and plan[j]):
                        pick = int(plan[j])
                if name == "one" and k - pick < b - plan[j] - 1:
                    pick = int(plan[j])
            trace[j] = [k, h, pick, pick != plan[j], rank[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h
        assert k == 0
    return out, trace, w[s + "_ref"] if name == "raw" else rank


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)


def direct(d, b, w, budget):
    return w["score_main"], route(d, w, "te", "main", budget)[0]


def extra_direct(d, b, w, budget):
    return u.extra(d, w, budget, route, MODES)
