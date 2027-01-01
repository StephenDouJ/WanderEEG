"""Expected holding time for the learned option, in planned inter-alert intervals."""

from .state_store import stage
import numpy as np
from . import trajectory as u

agent = u.u.load("matched")
last = agent.last
src = last.src
MODES = ("main", "short", "wide", "safe", "either", "rank", "initial")


def cache(tr, te):
    w = last.stop.cache(tr, te)
    last.stop.tables(w)
    with stage("matched") as z:
        w["price_teacher"] = z["fit_price_main"]
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w["opt_" + s + "_q"] = z["fit_opt_" + s + "_q"]
            w[s + "_teacher"] = z["ref" if s == "tr" else "main"]
    return w


def train(tr, te, w):
    st, i, l = last.examples(tr, w, "tr")
    ev, _, _ = last.examples(te, w, "te")
    n = tr.groupby("person").person.transform("size").to_numpy()[i]
    span = (l - i) * np.rint(n * w["tr_map"][:, 2] / 100) / n
    assert np.all(span > 0)
    y = np.c_[(span <= 1) * 1.0 - 0.5, (span <= 2) * 1.0 - 0.5, -np.log(span)]
    w["times"] = np.c_[i, l, span]
    buf = {"tr_group": np.repeat(w["tr_group"], 3)}
    src.base.fit(buf, st, ev, y)
    for key, v in buf.items():
        if key != "tr_group":
            w["time_" + key] = v


def proposal(w, s, budget, j, k, name):
    m = max(
        last.proposal(w, s, budget, j, k, "old"),
        last.proposal(w, s, budget, j, k, "solo"),
    )
    if name == "either":
        return m
    ok, _, p1, p2, l, s1, s2, sl = w["time_" + s + "_q"][3 * j + budget // 10 - 1, k]
    assert ok
    if name == "short":
        return min(m, p1)
    if name == "wide":
        return min(m, p2)
    if name == "safe":
        return min(m, p1 - s1, l - sl)
    return min(m, p1, l)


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
