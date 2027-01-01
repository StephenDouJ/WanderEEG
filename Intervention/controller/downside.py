"""Joint downside of gain in covered and timely errors over fitted Q members."""

from .state_store import stage
import numpy as np
from . import trajectory as u

wide = u.u.load("matching")
prior = wide.prior
src = prior.src
B = prior.B
MODES = ("main", "worst", "half", "expect", "wide", "rank", "initial")


def cache(tr, te):
    w = wide.cache(tr, te)
    with stage("horizon") as z:
        w.update({k[4:]: z[k] for k in z.files if k.startswith("fit_net")})
    return w


def members(d, w, s):
    i = w[s + "_map"][:, 0]
    x = np.c_[prior.prev.base.features(d)[i], w[s + "_desc"]]
    val = np.full((len(x), 2 if s == "tr" else 6, 2), np.nan)
    for g in range(3):
        mask = w[s + "_group"][i] == g if s == "tr" else np.ones(len(i), bool)
        for j, seed in enumerate((526, 527)):
            mu, sd, *model = [w[f"net{g}_{seed}_{l}"] for l in range(8)]
            val[mask, j if s == "tr" else 2 * g + j] = prior.net.a.predict(
                ((x[mask] - mu) / sd).clip(-3, 3), model
            )
    np.testing.assert_allclose(
        np.c_[val.mean(1), val.std(1)], w[s + "_q"], atol=1.0e-10, rtol=0
    )
    return val


def fit(tr, te, w):
    wide.fit(tr, te, w)
    for s, d in [("tr", tr), ("te", te)]:
        member = members(d, w, s)[w[s + "_match"]]
        ori = 1 - 2 * w[s + "_map"][:, 3]
        joint = np.min(
            ori[:, None, None] * (w[s + "_desc"][:, None, 4:5] + member), axis=2
        )
        # Equal mass empirical lower tail. In two-member folds the worst member
        # dominates every tail of size at most 1/2.
        low = np.sort(joint, axis=1)
        w[s + "_joint"] = np.c_[
            low[:, : max(1, len(low[0]) // 3)].mean(1),
            low[:, 0],
            low[:, : len(low[0]) // 2].mean(1),
            low.mean(1),
        ]


def proposal(w, s, row, name):
    if name == "wide":
        return wide.proposal(w, s, row, "wide")
    return w[s + "_joint"][row, MODES.index(name)]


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
            trace[j] = [k, h, pick, pick != plan[j], rank[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h
        assert k == 0
    return out, trace, rank


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
