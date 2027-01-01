"""SMDP options to defer one loss_gate alert with a fixed number of free opportunities."""

from .state_store import stage
import numpy as np
from protocol import dataset
from . import trajectory as u

anchor = u.u.load("loss_gate")
util = u.u.load("time_model")
src = anchor.src
MODES = ("main", "first", "period", "full", "mean", "rank", "initial")
B = (10, 20, 30)


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        tr.person.nunique() == 23
        and p not in set(tr.person)
        and "y" not in te
        and "lead" not in te
    )
    with stage("loss_gate") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        w = {"price_parent": old["price_main"]}
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            for tag in ("idx", "group", "score", "teacher"):
                w[s + "_" + tag] = old[s + "_" + tag]
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
            w[s + "_ref"] = z[key]
            w[s + "_rank"] = src.project(
                d,
                old,
                "loss",
                old[s + "_rank"],
                anchor.route(d, old, s, "loss", 20)[0],
                False,
            )
            for b in B:
                a, t, _ = anchor.route(d, old, s, "main", b)
                w[s + "_a" + str(b)] = a
                w[s + "_b" + str(b)] = t[:, 0].astype(int)
                w[s + "_bias" + str(b)] = old[s + "_bias" + str(b)]
    return w


def tables(w):
    for b in B:
        table = np.zeros((4, 43))
        for g in range(4):
            risk = w["tr_ref"][(w["tr_group"] != g) & (w["tr_a" + str(b)] == 0)]
            for k in range(1, 43):
                table[g, k] = np.maximum(risk, table[g, k - 1]).mean()
        w["prices" + str(b)] = table


def features(d, w, s):
    x = []
    rows = []
    ends = []
    limits = []
    lookup = np.full((len(d), 3), -1)
    r = w[s + "_ref"]
    for ix in d.groupby("person").indices.values():
        for t, j in enumerate(ix):
            h = len(ix) - t
            for a, b in enumerate(B):
                tag = str(b)
                k = w[s + "_b" + tag][j]
                if not w[s + "_a" + tag][j] or h == k:
                    continue
                assert 0 < k < h
                free = h - k
                limit = [1, min(free, round(len(ix) / round(len(ix) * b / 100))), free]
                price = w["prices" + tag][w[s + "_group"][j]]
                rec = d.iloc[j]
                hist = w[s + "_bias" + tag][j, 0]
                lookup[j, a] = len(rows)
                rows.append((j, k, b))
                limits.append(limit)
                x.append(
                    [
                        r[j],
                        w[s + "_score"][j],
                        w[s + "_rank"][j],
                        k / h,
                        k / 13,
                        h / 42,
                        free / 42,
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
                        *price[limit],
                    ]
                )
                if s == "tr":
                    later = ix[t + 1 :]
                    slots = later[w[s + "_a" + tag][later] == 0]
                    assert len(slots) == free
                    settled = []
                    for q in limit:
                        for offset, l in enumerate(slots[:q]):
                            if q - offset == 1 or r[l] >= price[q - offset - 1]:
                                break
                        settled.append(l)
                    ends.append(settled)
    w[s + "_lookup"] = lookup
    w[s + "_map"] = np.array(rows)
    w[s + "_limits"] = np.array(limits)
    w[s + "_interval_features"] = np.array(x)
    if s == "tr":
        w["ends"] = np.array(ends)


def train(tr, te, w):
    tables(w)
    for s, d in [("tr", tr), ("te", te)]:
        features(d, w, s)
    meta = dataset()
    m = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    timely = y * (m.lead.to_numpy() >= 2)
    i = w["tr_map"][:, 0]
    l = w["ends"]
    targets = np.c_[y[l] - y[i, None], timely[l] - timely[i, None]]
    w["returns"] = targets
    util.fit(w, targets, 526, "critic")


def choose(w, s, row, name):
    q = w["critic_" + s][row]
    value = q[:6] if name == "mean" else q[:6] - q[6:]
    score = np.minimum(value[:3], value[3:])
    a = {"first": 0, "period": 1, "full": 2}.get(name, int(score.argmax()))
    return a, score[a]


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
