"""Group-held-out calibration of the immediate and settlement returns of a short option."""

from .state_store import stage
import numpy as np
from . import trajectory as u

teacher = u.u.load("auxiliary")
base = teacher.base
src = base.src
B = base.B
MODES = ("main", "now", "later", "window", "all", "raw", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        p not in set(tr.person)
        and tr.person.nunique() == 23
        and "y" not in te
        and "lead" not in te
    )
    with stage("auxiliary") as z:
        w = {k[4:]: z[k] for k in z.files if k.startswith(("fit_tr_", "fit_te_"))}
    for s, d in [("tr", tr), ("te", te)]:
        np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
    return w


def fit(tr, te, w):
    y = base.outcomes(tr, w)
    err = y - w["tr_q"].mean(1)[:, :14]
    for z, b in enumerate(B):
        table = np.zeros((4, 2, 2, 4))
        for a in [0, 1]:
            t = 2 + 4 * z + 2 * (1 - a)
            ends = w["ends"][:, 2 * z + 1 - a]
            ok = (w["tr_a" + str(b)] == a) & (ends >= 0)
            for g in range(4):
                mask = ok & (w["tr_group"] != g)
                curr = np.c_[err[mask, :2], err[mask, t : t + 2]]
                ids = tr.person.values[mask]
                _, inv, n = np.unique(
                    ends[mask], return_inverse=True, return_counts=True
                )
                weight = 1 / n[inv]
                for p in np.unique(ids):
                    weight[ids == p] /= weight[ids == p].sum()
                table[g, a, 0] = np.average(curr, axis=0, weights=weight)
                table[g, a, 1] = curr.mean(0)
        w["adjust" + str(b)] = table


def train(tr, te, w):
    fit(tr, te, w)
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
    t = 2 + 4 * (budget // 10 - 1) + 2 * (1 - a)
    q = w[s + "_q"][j]
    e = w["adjust" + str(budget)][w[s + "_group"][j], a, int(name == "window")]
    now = q[:, :2] + (0 if name in ("raw", "later") else e[:2])
    later = q[:, t : t + 2] + (0 if name in ("raw", "now") else e[2:])
    diff = (now.clip(0, 1) - later.clip(0, 1)) * (1 - 2 * a)
    if name == "all":
        return diff.min()
    return min(diff.mean(0) - diff.std(0))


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
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = pick = int(plan[j])
            margin = 0.0
            b = w[s + "_b" + tag][j]
            if name == "free":
                pick = int(k > 0 and (k == h or raw[j] >= w["freeprice"][h - 1, k - 1]))
            elif k == b:
                if 0 < k < h and not (
                    a and name == "early" or not a and name == "late"
                ):
                    margin = propose(w, s, j, budget, a, name)
                    if margin > 0:
                        pick = 1 - a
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
