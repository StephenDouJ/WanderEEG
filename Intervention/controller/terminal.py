"""Terminal replacement option: settle at the last scheduled reminder, never look ahead at inference."""

from .state_store import stage
import numpy as np
from protocol import dataset
from . import trajectory as u

base = u.u.load("preference")
src = base.src
B = base.B
MODES = ("main", "unrestricted", "mean", "hits", "likely", "rank", "initial")


def cache(tr, te):
    w = base.cache(tr, te)
    with stage("preference") as z:
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            np.testing.assert_array_equal(z["fit_" + s + "_idx"], w[s + "_idx"])
            w[s + "_risk"] = z[key]
    return w


def features(d, w, s):
    f = []
    rows = []
    end = []
    lookup = np.full((len(d), 3), -1)
    for ix in d.groupby("person").indices.values():
        for t, j in enumerate(ix):
            h = len(ix) - t
            rec = d.iloc[j]
            risk = w[s + "_risk"]
            for z, budget in enumerate(B):
                tag = str(budget)
                plan = w[s + "_a" + tag]
                stock = w[s + "_b" + tag]
                k = stock[j]
                if not k or plan[j]:
                    continue
                past = ix[max(0, t - 4) : t]
                dev = 0 if not len(past) else risk[j] - risk[past].mean()
                freq = 0 if not len(past) else plan[past].mean()
                lookup[j, z] = len(rows)
                rows.append((j, k, budget))
                f.append(
                    [
                        risk[j],
                        w[s + "_rank"][j],
                        w[s + "_ref"][j],
                        k / h,
                        k / 13,
                        h / 42,
                        (h - k) / 42,
                        k - h * budget / 100,
                        freq,
                        dev,
                        rec.history,
                        rec.go_mean,
                        rec.go_var,
                        rec.go_diff,
                        rec.go_dev,
                        rec.miss,
                        rec.last_err,
                        rec.level,
                        rec.recent,
                        rec.slope,
                        rec.variation,
                    ]
                )
                if s == "tr":
                    l = ix[plan[ix] == 1][-1]
                    assert l > j
                    end.append((l, l == ix[-1]))
    w[s + "_lookup"] = lookup
    w[s + "_interval_features"] = np.array(f)
    w[s + "_map"] = np.array(rows)
    if s == "tr":
        w["end"] = np.array(end, dtype=int)


def train(tr, te, w):
    for s, d in [("tr", tr), ("te", te)]:
        features(d, w, s)
    meta = dataset()
    m = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    v = np.c_[y, y * (m.lead.to_numpy() >= 2)]
    i = w["tr_map"][:, 0]
    l, forced = w["end"].T
    w["returns"] = np.c_[v[i] - v[l], forced - 0.5]
    u.u.load("time_model").fit(w, w["returns"], 526, "net")
    for b in B:
        plan = w["tr_a" + str(b)]
        act = route(tr, w, "tr", "main", b)[0]
        w["oofgain" + str(b)] = np.array(
            [
                [p, np.sum(act[i] != plan[i]), (act[i] - plan[i]) @ tr.y.values[i]]
                for p, i in tr.groupby("person").indices.items()
            ]
        )


def propose(w, s, j, budget, name):
    row = w[s + "_lookup"][j, budget // 10 - 1]
    assert row >= 0
    q = w["net_" + s][row]
    a, b, c = q[:3] if name == "mean" else q[:3] - q[3:]
    if name == "hits":
        return min(a, c)
    if name == "unrestricted":
        return min(a, b)
    if name == "likely":
        return min(a, b, q[2])
    return min(a, b, c)


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    risk = w[s + "_risk"]
    if name in ("parent", "initial"):
        return plan, None, w[s + "_ref"]
    if name == "rank":
        return plan, None, risk
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = pick = int(plan[j])
            margin = 0.0
            b = w[s + "_b" + tag][j]
            if k == b and k and not a:
                margin = propose(w, s, j, budget, name)
                pick = int(margin > 0)
            elif k < b and a and b == 1:
                pick = 0
            trace[j] = [k, h, pick, pick != a, risk[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h and 0 <= b - a - k <= 1
        assert k == 0
    return out, trace, risk


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
