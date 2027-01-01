"""Train realized option returns from both sides of the reference, then abstain on disagreement."""

from .state_store import stage
import numpy as np
from . import trajectory as u
from protocol import dataset

base = u.u.load("paired")
src = base.src
B = base.B
MODES = ("main", "mean", "hits", "early", "late", "joint", "rank", "initial")


def cache(tr, te):
    with stage("paired") as z:
        w = {
            k[4:]: z[k]
            for k in z.files
            if k.startswith("fit_") and "net" not in k and "oofgain" not in k
        }
    for s, d in [("tr", tr), ("te", te)]:
        np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
    assert "y" not in te and "lead" not in te and not set(te.person) & set(tr.person)
    return w


def features(d, w, s):
    x = base.features(d, w, s)
    rank = w[s + "_rank"]
    q = w[s + "_pair"]
    cv = (d.go_var / d.go_mean.clip(lower=0.01)).to_numpy()
    f = []
    rows = []
    lookup = np.full((len(d), 3), -1)
    end = []
    for ix in d.groupby("person").indices.values():
        for t, j in enumerate(ix):
            h = len(ix) - t
            past = ix[max(0, t - 4) : t + 1]
            for z, budget in enumerate(B):
                tag = str(budget)
                plan = w[s + "_a" + tag]
                stock = w[s + "_b" + tag]
                a = int(plan[j])
                k = stock[j]
                if k in (0, h):
                    continue
                slots = h - k if a else k
                tab = w["pricepair" + tag][w[s + "_group"][j], 1 - a]
                margin = (1 - 2 * a) * (rank[j] - tab[slots])
                lookup[j, z] = len(rows)
                rows.append((j, k, budget))
                f.append(
                    [
                        *x[j],
                        *q[j],
                        cv[j],
                        cv[j] - cv[past].mean(),
                        rank[past].mean(),
                        a,
                        k / h,
                        k / 13,
                        h / 42,
                        slots / 42,
                        tab[slots],
                        margin,
                        w[s + "_bias" + tag][j, 0],
                    ]
                )
                if s == "tr":
                    for l in ix[t + 1 :]:
                        if plan[l] == a:
                            continue
                        slots -= 1
                        if (
                            slots == 0
                            or (rank[l] + q[l, 0] - tab[slots]) * (2 * a - 1) >= 0
                        ):
                            break
                    assert plan[l] != a
                    end.append(l)
    w[s + "_map"] = np.array(rows)
    w[s + "_lookup"] = lookup
    w[s + "_interval_features"] = np.array(f)
    if s == "tr":
        w["end"] = np.array(end)


def train(tr, te, w):
    for s, d in [("tr", tr), ("te", te)]:
        features(d, w, s)
    meta = dataset()
    m = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    target = np.c_[y, y * (m.lead.to_numpy() >= 2)]
    i, _, b = w["tr_map"].T
    a = np.column_stack([w["tr_a" + str(k)] for k in B])[i, b // 10 - 1]
    w["returns"] = (target[i] - target[w["end"]]) * (1 - 2 * a[:, None])
    base.base.util.fit(w, w["returns"], 526, "net")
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
    row = w[s + "_lookup"][j, budget // 10 - 1]
    assert row >= 0
    v = w["net_" + s][row]
    score = v[:2] if name == "mean" else v[:2] - v[2:]
    m = score[0] if name == "hits" else score.min()
    if name == "joint":
        q = w[s + "_pair"][j]
        m = min(
            m,
            min((1 - 2 * a) * q[:2] - q[2:])
            - abs(w[s + "_interval_features"][row, -2]),
        )
    return m


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    rank = w[s + "_rank"]
    if name in ("parent", "initial"):
        return plan, None, w[s + "_ref"]
    if name == "rank":
        return plan, None, rank
    q = w[s + ("_point" if name == "point" else "_pair")]
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = pick = int(plan[j])
            margin = 0.0
            b = w[s + "_b" + tag][j]
            V, C = w["pricepair" + tag][w[s + "_group"][j]]
            delta = q[j, :2]
            sd = q[j, 2:] if name != "mean" else 0.0
            if k == b:
                if 0 < k < h and not (
                    a and name == "early" or not a and name == "late"
                ):
                    margin = propose(w, s, j, budget, a, name)
                    if margin > 0:
                        pick = 1 - a
            elif k < b and a:
                pick = int(b > 1 and rank[j] + delta[0] > C[b - 1])
            elif k > b and not a:
                pick = int(h - b == 1 or rank[j] + delta[0] >= V[h - b - 1])
            trace[j] = [k, h, pick, pick != a, rank[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h and abs(k - b + a) <= 1
        assert k == 0
    return out, trace, rank
