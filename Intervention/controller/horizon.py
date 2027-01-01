"""Whole horizon policy improvement: exact marginal continuation reward for every feasible stock."""

import numpy as np
from . import trajectory as u
from protocol import dataset

prev = u.u.load("contrast")
src = prev.src
B = prev.B
net = u.u.load("marginal")
cache = prev.cache
MODES = ("main", "mean", "single", "follow", "one", "rank", "initial")


def prices(v):
    # E[max(X, t)] from a tabulated empirical distribution
    v = np.sort(v)
    tail = np.r_[v[::-1].cumsum()[::-1], 0.0]
    table = np.zeros((43, 43))
    val = np.zeros(44)
    for h in range(1, 43):
        t = np.diff(val)
        j = np.searchsorted(v, t)
        val[1:] = val[:-1] + (tail[j] + t * j) / len(v)
        table[h] = np.diff(val)
        assert np.all(np.diff(table[h]) <= 1e-10)
    return table


def tables(w):
    for b in B:
        w["cost" + str(b)] = np.array(
            [
                [
                    prices(
                        w["tr_rank"][(w["tr_group"] != g) & (w["tr_a" + str(b)] == a)]
                    )
                    for a in [0, 1]
                ]
                for g in range(4)
            ]
        )


def states(d, w, s):
    rank = w[s + "_rank"]
    x = prev.base.features(d)
    lookup = np.full((len(d), 3, 14), -1, int)
    rows = []
    desc = []
    future = []
    for ix in d.groupby("person").indices.values():
        n = len(ix)
        group = w[s + "_group"][ix[0]]
        for z, budget in enumerate(B):
            start = round(n * budget / 100)
            tag = str(budget)
            tab = w["cost" + tag][group]
            seq = [[], []]
            for step, j in enumerate(ix[::-1]):
                h = step + 1
                a = int(w[s + "_a" + tag][j])
                nominal = w[s + "_b" + tag][j]
                left = nominal - a
                for k in range(max(1, start - (n - h)), min(h - 1, start) + 1):
                    sel = int(k <= left)
                    m = left if sel else h - 1 - left
                    r = k if sel else k - left
                    assert 1 <= r <= m
                    cost = tab[sel, m, r - 1]
                    pick = int(a > sel or (a == sel and rank[j] >= cost))
                    gap = rank[j] - cost
                    lookup[j, z, k] = len(rows)
                    rows.append((j, z, k, pick))
                    desc.append(
                        [
                            a,
                            sel,
                            rank[j],
                            cost,
                            gap,
                            nominal / h,
                            k / h,
                            (k - nominal) / 13,
                            h / 42,
                            m / 42,
                            r / m,
                            budget / 30,
                        ]
                    )
                    if s == "tr":
                        assert len(seq[sel]) == m
                        future.append(seq[sel][r - 1])
                if s == "tr":
                    # The selected set of size r is the first r positions of
                    # this list. Its order is determined by scores, never labels.
                    m = len(seq[a])
                    slot = int(np.sum(rank[j] < tab[a, m, :m]))
                    seq[a].insert(slot, j)
    rows = np.array(rows)
    desc = np.array(desc)
    order = np.argsort(rows[:, 0] * 100 + rows[:, 1] * 20 + rows[:, 2])
    rows = rows[order]
    desc = desc[order]
    lookup[tuple(rows[:, :3].T)] = np.arange(len(rows))
    w[s + "_lookup"] = lookup
    w[s + "_map"] = rows
    w[s + "_desc"] = desc
    if s == "tr":
        w["pivot"] = np.array(future)[order]
    return np.c_[x[rows[:, 0]], desc]


def fit(tr, te, w):
    tables(w)
    x = states(tr, w, "tr")
    z = states(te, w, "te")
    meta = dataset()
    m = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    v = np.c_[y, y * (m.lead.to_numpy() >= 2)]
    i, h, k, _ = w["tr_map"].T
    idx = i * 3 + h
    l = w["pivot"]
    assert (l > i).all()
    np.testing.assert_array_equal(tr.person.to_numpy()[i], tr.person.to_numpy()[l])
    target = w["returns"] = v[i] - v[l] - w["tr_desc"][:, 4:5]
    out = np.zeros((len(x), 4))
    hold = []
    for g in range(3):
        mask = w["tr_group"][i] != g
        mu = x[mask].mean(0)
        sd = x[mask].std(0).clip(1e-6)
        norm = lambda a: ((a - mu) / sd).clip(-3, 3)
        seq = []
        for seed in (526, 527):
            model = net.learn(norm(x[mask]), target[mask], idx[mask], seed)
            for j, p in enumerate([mu, sd, *model]):
                w[f"net{g}_{seed}_{j}"] = p
            seq.append(net.a.predict(norm(x[~mask]), model))
            hold.append(net.a.predict(norm(z), model))
        out[~mask] = np.c_[np.mean(seq, 0), np.std(seq, 0)]
    w["tr_q"] = out
    w["te_q"] = np.c_[np.mean(hold, 0), np.std(hold, 0)]


def train(tr, te, w):
    fit(tr, te, w)
    for b in B:
        plan = w["tr_a" + str(b)]
        act = route(tr, w, "tr", "main", b)[0]
        w["oofgain" + str(b)] = np.array(
            [
                [p, np.sum(act[i] != plan[i]), (act[i] - plan[i]) @ tr.y.values[i]]
                for p, i in tr.groupby("person").indices.items()
            ]
        )


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    rank = w[s + "_rank"]
    if name in ("parent", "initial"):
        return plan, None, w[s + "_ref"]
    if name == "rank":
        return plan, None, rank
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            b = w[s + "_b" + tag][j]
            margin = 0.0
            pick = int(k == h)
            if 0 < k < h:
                row = w[s + "_lookup"][j, budget // 10 - 1, k]
                assert row >= 0
                pick = w[s + "_map"][row, 3]
                gap = w[s + "_desc"][row, 4]
                q = w[s + "_q"][row]
                diff = (1 - 2 * pick) * (gap + q[:2]) - (0 if name == "mean" else q[2:])
                margin = diff[0] if name == "single" else diff.min()
                if margin > 0 and name != "follow":
                    pick = 1 - pick
                if name == "one" and abs(k - pick - b + plan[j]) > 1:
                    pick = int(plan[j])
            trace[j] = [k, h, pick, pick != plan[j], rank[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h
        assert k == 0
    return out, trace, rank


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
