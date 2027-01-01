"""A veto needs evidence beyond model disagreement on each side."""

from .state_store import stage
import numpy as np
from . import trajectory as u

prev = u.u.load("feedback")
old = prev.old
src = prev.src
MODES = ("main", "gain", "loss", "total", "nobias", "rank", "initial")


def cache(tr, te):
    w = prev.guard.cache(tr, te)
    with stage("feedback") as z:
        w["price_new"] = z["fit_price_main"]
        for s, key in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank"] = z[key]
            for tag in (
                "damage_" + s,
                s + "_lookup",
                *[s + "_bias" + str(b) for b in (10, 20, 30)],
            ):
                w[tag] = z["fit_" + tag]
    return w


def proposal(w, s, budget, j, k, name):
    m = old.time.proposal(w, s, budget, j, k, "short")
    if m <= 0 or name == "rank":
        return m
    r = w[s + "_lookup"][j, budget // 10 - 1]
    gain, loss, forced, g, l, f = w["damage_" + s][r]
    bias = w[f"{s}_bias{budget}"][j, 0] if name != "nobias" else 0.0
    if name == "total":
        forced, f = loss, l
    veto = forced - gain + bias
    if name != "gain":
        veto -= f
    if name != "loss":
        veto -= g
    return 0.0 if veto > 0 else m


def route(d, w, s, name, budget):
    orig = w[s + "_" + {10: "low", 20: "nominal", 30: "high"}[budget]]
    if name in ("parent", "initial"):
        return old.route(d, w, s, "main", budget)[0], None, w[s + "_ref"]
    score = w[s + "_score"]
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
    return out, trace, w[s + "_rank"]


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    return src.run(tr, te, ref, b, w, route, MODES)
