"""Policy evaluation of two short options. Neither the current action nor a policy score enters the critic."""

from .state_store import stage
from functools import lru_cache
import numpy as np
from protocol import dataset, DATA
import pandas as pd
from . import trajectory as u

src = u.u.load("forced")
B = (10, 20, 30)
MODES = ("main", "mean", "early", "late", "free", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    w = {}
    assert (
        tr.person.nunique() == 23
        and p not in set(tr.person)
        and "lead" not in te
        and "y" not in te
    )
    with stage("pooled") as z:
        for s, d, k in [("tr", tr, "ref"), ("te", te, "main")]:
            for tag in [
                "idx",
                "group",
                "ref",
                "a10",
                "a20",
                "a30",
                "b10",
                "b20",
                "b30",
            ]:
                w[s + "_" + tag] = z["fit_" + s + "_" + tag]
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
            w[s + "_rank"] = z[k]
    return w


@lru_cache(None)
def raw(p):
    f = pd.read_csv(
        DATA / f"beh_{p}_sart.csv", usecols=["trigger", "resp.corr", "resp.rt"]
    )
    return f.trigger.values == 44, f["resp.corr"].values == 0, f["resp.rt"].values


@lru_cache(None)
def past(p, j):
    go, bad, rt = [v[:j] for v in raw(p)]
    ng = np.flatnonzero(~go)[-1]
    ix = np.flatnonzero(go & ~bad & np.isfinite(rt))
    old = ix[ix < j - 9][-48:]
    hist = rt[old] if len(old) >= 4 else np.array([0.25, 0.30, 0.35, 0.40, 0.45, 0.5])
    pct = (rt[ix, None] > hist).mean(1) - 0.5
    before = pct[ix < ng][-3:]
    after = pct[ix > ng]
    pre = before.sum() / max(len(before), 1)
    post = after.sum() / max(len(after), 1)
    end = pct[-3:].sum() / max(1, len(pct[-3:]))
    return [
        len(old) / 48,
        len(after) / 8,
        (j - ng - 1) / 8,
        pre,
        post,
        post - pre,
        end,
        end - post,
        bad[ng] * (post - pre),
        bad[ng] * end,
        float(np.median(hist)),
    ]


def features(d):
    return np.c_[
        np.array([past(p, j) for p, j in zip(d.person, d.idx)]),
        d.go_mean,
        d.go_var,
        d.go_diff,
        d.go_dev,
        d.miss,
        d.last_err,
        d.history,
        d.level,
        d.recent,
        d.variation,
        d.slope,
        d["shift"],
    ]


def outcomes(tr, w):
    meta = dataset()
    m = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    v = np.c_[y, y * (m.lead.to_numpy() >= 2)]
    ends = np.full((len(tr), 6), -1, dtype=int)
    for ix in tr.groupby("person").indices.values():
        for b, budget in enumerate(B):
            nxt = [-1, -1]
            plan = w["tr_a" + str(budget)]
            for j in ix[::-1]:
                ends[j, 2 * b : 2 * b + 2] = nxt
                nxt[int(plan[j])] = j
    w["ends"] = ends
    return np.c_[
        v, np.where((ends >= 0)[:, :, None], v[ends], np.nan).reshape(len(y), -1)
    ]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -32.0, 32.0)))


def learn(x, y, seed):
    rng = np.random.default_rng(seed)
    sizes = [x.shape[1], 32, 16, y.shape[1]]
    p = []
    for l, r in zip(sizes, sizes[1:]):
        p.extend([rng.normal(0, np.sqrt(2 / (l + r)), (l, r)), np.zeros(r)])
    m = [np.zeros_like(k) for k in p]
    v = [k.copy() for k in m]
    for t in range(1, 81):
        A, b, C, d, E, f = p
        h = np.tanh(x @ A + b)
        z = np.tanh(h @ C + d)
        o = np.nan_to_num(sigmoid(z @ E + f) - y) / len(x)
        r = (o @ E.T) * (1 - z * z)
        q = (r @ C.T) * (1 - h * h)
        for j, g in enumerate(
            (x.T @ q, q.sum(0), h.T @ r, r.sum(0), z.T @ o, o.sum(0))
        ):
            if j % 2 == 0:
                g = g + 0.002 * p[j]
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            p[j] -= (
                0.003 * m[j] / (1 - 0.9**t) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1.0e-8)
            )
    return [*p[::2], *p[1::2]]


def fit(tr, te, w):
    x = features(tr)
    z = features(te)
    target = outcomes(tr, w)
    out = np.zeros((len(x), 2, target.shape[1]))
    hold = []
    for g in range(3):
        mask = w["tr_group"] != g
        mu = x[mask].mean(0)
        sd = x[mask].std(0).clip(1e-6)
        norm = lambda a: ((a - mu) / sd).clip(-3, 3)
        for j, seed in enumerate([526, 527]):
            net = learn(norm(x[mask]), target[mask], seed)
            for i, a in enumerate([mu, sd, *net]):
                w[f"net{g}_{seed}_{i}"] = a
            out[~mask, j] = sigmoid(src.base.a.predict(norm(x[~mask]), net))
            hold.append(sigmoid(src.base.a.predict(norm(z), net)))
    w["tr_q"] = out
    w["te_q"] = np.stack(hold, 1)


def train(tr, te, w):
    fit(tr, te, w)
    w["freeprice"] = src.a.price_table(w["tr_q"][:, :, 0].mean(1))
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
    q = w[s + "_q"][j]
    t = 2 + 4 * (budget // 10 - 1) + 2 * (1 - a)
    diff = (q[:, :2] - q[:, t : t + 2]) * (1 - 2 * a)
    return min(diff.mean(0) - (0 if name == "mean" else diff.std(0)))


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    rank = w[s + "_rank"]
    if name in ("parent", "initial"):
        return plan, None, w[s + "_ref"]
    if name == "rank":
        return plan, None, rank
    raw = w[s + "_q"][:, :, 0].mean(1)
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = pick = int(plan[j])
            margin = 0.0
            b = w[s + "_b" + tag][j]
            if name == "free":
                pick = int(k > 0 and (k == h or raw[j] >= w["freeprice"][h - 1, k - 1]))
            elif k == b:
                if 0 < k < h and not (
                    a and name == "early" or not a and name == "late"
                ):
                    margin = propose(w, s, j, budget, a, name)
                    if margin > 0:
                        pick = 1 - a
            elif k < b and a:
                pick = 0
            elif k > b and not a:
                pick = 1
            trace[j] = [k, h, pick, pick != a, raw[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h and (name == "free" or abs(k - b + a) <= 1)
        assert k == 0
    return out, trace, raw if name == "free" else rank


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
