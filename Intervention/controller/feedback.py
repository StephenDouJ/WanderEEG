"""Historical residual difference for nominal alerts versus waits, prefix-only."""

from .state_store import stage
import numpy as np
from model.common import source
from . import trajectory as u

guard = u.u.load("mandatory")
old = guard.old
src = guard.src
MODES = ("main", "naked", "selected", "recent", "rank", "initial")


def cache(tr, te):
    w = guard.cache(tr, te)
    with stage("mandatory") as z:
        w["price_safe"] = z["fit_price_safe"]
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w["damage_" + s] = z["fit_damage_" + s]
            w[s + "_lookup"] = z["fit_" + s + "_lookup"]
            a, _, rank = guard.route(d, w, s, "safe", 20)
            w[s + "_rank"] = src.project(d, w, "safe", rank, a, False)
            if s == "te":
                np.testing.assert_allclose(
                    w[s + "_rank"], z["safe"], atol=1e-12, rtol=0
                )
    return w


def train(tr, te, w):
    for s, d in [("tr", tr), ("te", te)]:
        for budget, key in [(10, "low"), (20, "nominal"), (30, "high")]:
            bias = np.zeros((len(d), 4))
            orig = w[s + "_" + key]
            for p, ix in d.groupby("person").indices.items():
                go, bad, _ = source(p)
                n = np.zeros(2)
                acc = np.zeros(2)
                prior = len(ix) / round(len(ix) * budget / 100)
                for t, j in enumerate(ix):
                    if not t:
                        continue
                    last = ix[t - 1]
                    a = int(w[s + "_idx"][last, 1])
                    assert a + 9 <= w[s + "_idx"][j, 1]
                    y = float(bad[a : a + 9][~go[a : a + 9]][0])
                    error = y - w[s + "_score"][last]
                    k = int(orig[last])
                    n[k] += 1
                    acc[k] += error
                    val = acc / (n + prior)
                    raw = acc / n.clip(1)
                    bias[j] = [
                        val[1] - val[0],
                        raw[1] - raw[0],
                        val[1],
                        error * (2 * k - 1) / (1 + prior),
                    ]
            w[f"{s}_bias{budget}"] = bias


def proposal(w, s, budget, j, k, name):
    m = old.time.proposal(w, s, budget, j, k, "short")
    if m <= 0 or name == "rank":
        return m
    r = w[s + "_lookup"][j, budget // 10 - 1]
    gain, _, forced = w["damage_" + s][r, :3]
    col = ("main", "naked", "selected", "recent").index(name)
    return min(m, gain - forced - w[f"{s}_bias{budget}"][j, col])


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
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
