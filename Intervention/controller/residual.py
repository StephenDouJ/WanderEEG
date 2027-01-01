"""Fit residual option values for every waiting position of loss_gate."""

from .state_store import stage
import numpy as np
from protocol import dataset
from . import trajectory as u

base = u.u.load("defer")
src = base.src
util = base.util
MODES = ("main", "pair", "risk", "raw", "rank", "initial")
B = base.B


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        tr.person.nunique() == 23
        and p not in set(tr.person)
        and "y" not in te
        and "lead" not in te
    )
    with stage("option_values") as z:
        w = {"price_parent": z["fit_price_parent"]}
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            for tag in (
                "idx",
                "group",
                "score",
                "ref",
                "teacher",
                "a10",
                "a20",
                "a30",
                "b10",
                "b20",
                "b30",
                "bias10",
                "bias20",
                "bias30",
            ):
                w[s + "_" + tag] = z["fit_" + s + "_" + tag]
            w[s + "_rank"] = z[key]
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
    return w


def tables(w):
    for b in B:
        tab = np.ones((4, 14))
        for g in range(4):
            v = w["tr_ref"][(w["tr_group"] != g) & (w["tr_a" + str(b)] == 1)]
            for k in range(1, 14):
                tab[g, k] = np.minimum(v, tab[g, k - 1]).mean()
        w["cost" + str(b)] = tab


def features(d, w, s):
    x = []
    rows = []
    ends = []
    lookup = np.full((len(d), 3), -1)
    r = w[s + "_ref"]
    for ix in d.groupby("person").indices.values():
        for t, j in enumerate(ix):
            h = len(ix) - t
            for a, b in enumerate(B):
                tag = str(b)
                k = w[s + "_b" + tag][j]
                if w[s + "_a" + tag][j] or not k:
                    continue
                assert 0 < k < h
                price = w["cost" + tag][w[s + "_group"][j]]
                rec = d.iloc[j]
                hist = w[s + "_bias" + tag][j, 0]
                lookup[j, a] = len(rows)
                rows.append((j, k, b))
                x.append(
                    [
                        r[j],
                        price[k],
                        r[j] - price[k],
                        k / h,
                        k / 13,
                        h / 42,
                        t / len(ix),
                        hist,
                        rec.go_mean,
                        rec.go_var,
                        rec.go_diff,
                        rec.go_dev,
                        rec.history,
                        rec.miss,
                        rec.last_err,
                        rec.level,
                        rec.recent,
                        rec.slope,
                        rec.variation,
                        w[s + "_score"][j],
                        w[s + "_teacher"][j],
                    ]
                )
                if s == "tr":
                    later = ix[t + 1 :]
                    slots = later[w[s + "_a" + tag][later] == 1]
                    assert len(slots) == k
                    for offset, l in enumerate(slots):
                        if k - offset == 1 or r[l] <= price[k - offset - 1]:
                            break
                    ends.append(l)
    w[s + "_lookup"] = lookup
    w[s + "_map"] = np.array(rows)
    w[s + "_interval_features"] = np.array(x)
    if s == "tr":
        w["ends"] = np.array(ends)


def targets(tr, w):
    meta = dataset()
    m = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    timely = y * (m.lead.to_numpy() >= 2)
    i = w["tr_map"][:, 0]
    l = w["ends"]
    r = w["tr_ref"]
    return np.c_[y[i] - y[l], timely[i] - timely[l], r[i] - r[l]]


def train(tr, te, w):
    tables(w)
    for s, d in [("tr", tr), ("te", te)]:
        features(d, w, s)
    w["returns"] = targets(tr, w)
    util.fit(w, w["returns"] - w["tr_interval_features"][:, 2:3], 526, "critic")


def choose(w, s, row, name):
    q = w["critic_" + s][row]
    gap = w[s + "_interval_features"][row, 2]
    v = q[:3] + gap
    if name != "raw":
        v = v - q[3:]
    if name == "pair":
        return v[:2].min()
    if name == "risk":
        return v[2]
    return v.min()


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
        for t, j in enumerate(ix):
            h = len(ix) - t
            action = int(plan[j])
            pick = action
            margin = 0.0
            b = w[s + "_b" + tag][j]
            if k < b and action:
                price = w["cost" + tag][w[s + "_group"][j], b - 1]
                if b == 1 or r[j] <= price:
                    pick = 0
            elif k == b and k and not action:
                row = w[s + "_lookup"][j, budget // 10 - 1]
                assert row >= 0
                margin = choose(w, s, row, name)
                if margin > 0:
                    pick = 1
            trace[j] = [k, h, pick, margin > 0, r[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h and 0 <= b - action - k <= 1
        assert k == 0
    return out, trace, rank


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
