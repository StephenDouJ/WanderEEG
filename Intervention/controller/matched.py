"""Two loan proposals; per-person matched returns from other training groups only."""

from .state_store import stage
import numpy as np
from protocol import dataset
from . import trajectory as u

last = u.u.load("continuation")
stop = last.stop
src = last.src
MODES = ("main", "either", "hit", "one", "two", "rank", "initial")


def cache(tr, te):
    w = stop.cache(tr, te)
    stop.tables(w)
    with stage("continuation") as z:
        w["price_teacher"] = z["fit_price_solo"]
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w["opt_" + s + "_q"] = z["fit_opt_" + s + "_q"]
            a, _, raw = last.route(d, w, s, "solo", 20)
            w[s + "_teacher"] = src.project(d, w, "teacher", raw, a, False)
            if s == "te":
                np.testing.assert_allclose(
                    w[s + "_teacher"], z["solo"], rtol=0, atol=1e-12
                )
    return w


def train(tr, te, w):
    st, i, l = last.examples(tr, w, "tr")
    ev, _, _ = last.examples(te, w, "te")
    meta = dataset()
    meta = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(meta[["person", "idx"]].values, w["tr_idx"])
    y = tr.y.to_numpy()
    v = y * (meta.lead.to_numpy() >= 2)
    gain = np.c_[y[i] - y[l], v[i] - v[l]]
    w["settled"] = np.c_[i, l, gain]
    who = w["tr_idx"][i, 0]
    grp = w["tr_group"][i]
    cols = [0, 1, 2, 3, 6, 7, 8, 13, 14, 16, 17, 18, 19, 20]
    x = st[0][:, cols]
    for s, points in [("tr", st), ("te", ev)]:
        z = points[0][:, cols]
        match = np.zeros((len(w[s + "_idx"]), 3, 2))
        for r, (j, k, budget) in enumerate(w[s + "_map"]):
            a = last.proposal(w, s, budget, j, k, "old")
            b = last.proposal(w, s, budget, j, k, "solo")
            if max(a, b) <= 0:
                continue
            m = (grp != w[s + "_group"][j]) & (w["tr_map"][:, 2] == budget)
            idx = np.flatnonzero(m)
            scale = x[m].std(0).clip(1e-6)
            dist = np.square(((x[m] - z[r]) / scale).clip(-4, 4)).sum(1)
            ordered = idx[np.argsort(dist, kind="stable")]
            _, pos = np.unique(who[ordered], return_index=True)
            keep = ordered[np.sort(pos)[: round(np.sqrt(len(pos)))]]
            match[j, budget // 10 - 1] = gain[keep].mean(0)
        w[s + "_match"] = match


def proposal(w, s, budget, j, k, name):
    a = last.proposal(w, s, budget, j, k, "old")
    b = last.proposal(w, s, budget, j, k, "solo")
    net, early = w[s + "_match"][j, budget // 10 - 1]
    if name == "either":
        return max(a, b)
    prop = a if name == "one" else b if name == "two" else max(a, b)
    return min(prop, net) if name == "hit" else min(prop, net, early)


def route(d, w, s, name, budget):
    orig = w[s + "_" + {10: "low", 20: "nominal", 30: "high"}[budget]]
    if name in ("parent", "initial"):
        return orig, None, w[s + "_ref"]
    score = w[s + "_score"]
    if name == "rank":
        return orig, None, w[s + "_teacher"]
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    tag = "score"
    for ix in d.groupby("person").indices.values():
        k = b = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            table = w[f"table_{tag}_{budget}"][w[s + "_group"][j]]
            act = int(orig[j])
            pick = act
            m = 0.0
            if k == b and not act and k:
                m = proposal(w, s, budget, j, k, name)
                pick = int(m > 0)
            elif k < b and act:
                pick = int(b > 1 and score[j] > table[b - 1])
            trace[j] = [k, h, pick, m > 0, score[j], b, m]
            out[j] = pick
            k -= pick
            b -= act
            assert 0 <= k < h and 0 <= b - k <= 1
        assert k == b == 0
    return out, trace, w[s + "_teacher"]
