"""Cross-fit the value realized by the option selected by the first critic."""

from .state_store import stage
import numpy as np
from . import trajectory as u

prior = u.u.load("defer")
src = prior.src
MODES = ("main", "relaxed", "protect", "review", "raw", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        p not in set(tr.person)
        and tr.person.nunique() == 23
        and "y" not in te
        and "lead" not in te
    )
    with stage("defer") as z:
        w = {
            k[4:]: z[k]
            for k in z.files
            if k.startswith("fit_") and not k.startswith("fit_critic_net")
        }
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
    return w


def features(w, s):
    q = w["critic_" + s]
    pred = q[:, :6] - q[:, 6:]
    v = np.minimum(pred[:, :3], pred[:, 3:])
    a = v.argmax(1)
    r = np.arange(len(a))
    w[s + "_which"] = a
    w[s + "_margin"] = v.max(1)
    x = w[s + "_interval_features"]
    i, k, b = w[s + "_map"].T
    stage = i * 0.0
    for who in np.unique(w[s + "_idx"][:, 0]):
        ix = np.flatnonzero(w[s + "_idx"][:, 0] == who)
        m = np.isin(i, ix)
        stage[m] = (i[m] - ix[0]) / len(ix)
    return np.c_[
        x[:, :8],
        stage,
        b / 100,
        np.eye(3)[a],
        v.max(1),
        v.min(1),
        v.std(1),
        q[r, a],
        q[r, a + 3],
        q[r, a + 6],
        q[r, a + 9],
    ]


def train(tr, te, w):
    ft = features(w, "tr"), features(w, "te")
    a = w["tr_which"]
    r = np.arange(len(a))
    i = w["tr_map"][:, 0]
    y = w["returns"]
    w["responses"] = np.c_[y[r, a], y[r, a + 3], 0.5 - tr.y.to_numpy()[i]]
    prior.util.fit(w, w["responses"], 1101, "reviewer", ft)


def choose(w, s, row, name):
    a = w[s + "_which"][row]
    raw = w[s + "_margin"][row]
    gain, timely, skip, sg, st, ss = w["reviewer_" + s][row]
    net = min(gain - sg, timely - st)
    score = min(raw, net, skip - ss)
    if name == "raw":
        score = raw
    if name == "protect":
        score = min(raw, skip - ss)
    if name == "review":
        score = min(raw, net)
    if name == "relaxed":
        score = min(raw, gain, timely, skip)
    return a, score


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    r = w[s + "_ref"]
    if name in ("parent", "initial"):
        return plan, None, r
    rank = w[s + "_rank"]
    if name == "rank":
        return plan, None, rank
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        owed = 0
        for t, j in enumerate(ix):
            h = len(ix) - t
            action = int(plan[j])
            pick = action
            margin = 0.0
            b = w[s + "_b" + tag][j]
            assert k == b + int(owed > 0)
            if owed and not action:
                price = w["prices" + tag][w[s + "_group"][j], owed - 1]
                if owed == 1 or r[j] >= price:
                    pick = 1
                    owed = 0
                else:
                    owed -= 1
            elif not owed and action and h > b:
                row = w[s + "_lookup"][j, budget // 10 - 1]
                assert row >= 0
                a, margin = choose(w, s, row, name)
                if margin > 0:
                    pick = 0
                    owed = w[s + "_limits"][row, a]
            trace[j] = [k, h, pick, owed, r[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h
        assert k == owed == 0
    return out, trace, rank


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
