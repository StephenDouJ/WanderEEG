"""Fit the same stopping option used in deployment, only on nominal trajectories."""

import numpy as np
from . import trajectory as u
from protocol import dataset

stop = u.u.load("skip")
prev = stop.prev
src = prev.src
MODES = ("main", "mean", "cost", "solo", "old", "rank", "initial")


def examples(d, w, s):
    f = []
    rows = []
    targets = []
    rank = w[s + "_score"]
    for budget, key in [(10, "low"), (20, "nominal"), (30, "high")]:
        orig = w[s + "_" + key]
        tab = w[f"table_score_{budget}"]
        for ix in d.groupby("person").indices.values():
            b = B = round(len(ix) * budget / 100)
            alerts = ix[orig[ix] > 0]
            for t, j in enumerate(ix):
                table = tab[w[s + "_group"][j]]
                if orig[j]:
                    b -= 1
                    continue
                if not b:
                    continue
                q = w["new_" + s + "_q"][j, b]
                assert q[0]
                r = d.iloc[j]
                f.append(
                    [
                        rank[j],
                        table[b],
                        b / B,
                        b / (len(ix) - t),
                        b / 13,
                        (len(ix) - t) / 42,
                        q[1],
                        *q[2:8],
                        r.go_mean,
                        r.go_var,
                        r.go_diff,
                        r.go_dev,
                        r.history,
                        r.miss,
                        r.last_err,
                        r.level,
                        r.recent,
                        r.slope,
                        r.variation,
                    ]
                )
                rows.append((j, b, budget))
                if s == "tr":
                    for a, l in enumerate(alerts[B - b :]):
                        if b - a == 1 or rank[l] <= table[b - a - 1]:
                            break
                    assert j < l
                    targets.append(l)
    order = np.lexsort((np.array(rows)[:, 2], np.array(rows)[:, 0]))
    j, k, bd = np.array(rows)[order].T
    group = (bd // 10) - 1
    # Encode budget in the window key, avoiding collisions for equal remaining counts.
    packed = 3 * j + group
    mat = np.asarray(f)[order]
    gap = mat[:, 0] - mat[:, 1]
    st = mat, packed, k, np.zeros(len(j)), np.zeros(3 * len(d)), gap
    w[s + "_map"] = np.c_[j, k, bd]
    return st, j, (np.array(targets)[order] if s == "tr" else None)


def train(tr, te, w):
    st, i, l = examples(tr, w, "tr")
    ev, _, _ = examples(te, w, "te")
    m = dataset()
    m = m[m.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    timely = y * (m.lead.to_numpy() >= 2)
    r, c = st[0][:, :2].T
    goals = np.c_[y[i] - r, y[l] - c, timely[i] - timely[l] - (r - c)]
    w["labels"] = np.c_[i, l, goals]
    buf = {"tr_group": np.repeat(w["tr_group"], 3)}
    src.base.fit(buf, st, ev, goals)
    for key, value in buf.items():
        if key != "tr_group":
            w["opt_" + key] = value


def proposal(w, s, budget, j, k, name):
    q = w["new_" + s + "_q"][j, k]
    old = min(
        prev.margin(q, "instant"),
        w[s + "_score"][j]
        + q[2]
        - q[5]
        - w[f"table_score_{budget}"][w[s + "_group"][j], k],
    )
    if name == "old":
        return old
    p = w["opt_" + s + "_q"][3 * j + budget // 10 - 1, k]
    ok, gap, now, cost, early, t, v, z = p
    assert ok
    net = min(gap + now - cost - t - v, gap + early - z)
    if name == "mean":
        net = min(gap + now - cost, gap + early)
    if name == "cost":
        net = gap + q[2] - q[5] - cost - v
    if name == "solo":
        return net
    return min(old, net)


def route(d, w, s, name, budget):
    orig = w[s + "_" + {10: "low", 20: "nominal", 30: "high"}[budget]]
    if name in ("parent", "initial"):
        return orig, None, w[s + "_ref"]
    score = w[s + "_score"]
    if name == "rank":
        return orig, None, score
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
    return out, trace, score
