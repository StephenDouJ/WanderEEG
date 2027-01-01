"""Paired residual critic on within-person, cross-action opportunities."""

from .state_store import stage
import numpy as np
from scipy.sparse import csr_matrix
from protocol import dataset
from . import trajectory as u

base = u.u.load("defer")
src = base.src
B = (10, 20, 30)
MODES = ("main", "point", "early", "late", "mean", "rank", "initial")


def cache(tr, te):
    w = base.cache(tr, te)
    with stage("transported") as z:
        w["price_teacher"] = z["fit_price_mean"]
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank"] = src.project(
                d, w, "teacher", z["fit_" + s + "_mean"], w[s + "_a20"], False
            )
        np.testing.assert_allclose(w["te_rank"], z["mean"], rtol=0, atol=1.0e-12)
    return w


def graph(person, acts, y):
    n = len(person)
    P = np.zeros((n, n))
    scale = np.zeros(n)
    pairs = []
    for p in np.unique(person):
        ix = np.where(person == p)[0]
        scale[ix] = 1 / len(ix)
        for plan in acts:
            left = ix[plan[ix] == 0]
            right = ix[plan[ix] == 1]
            a, b = y[left, 0].sum(), len(right) - y[right, 0].sum()
            pairs.append(
                [
                    p,
                    len(right),
                    a,
                    b,
                    min(a, b),
                    a * b,
                    (len(left) - a) * (len(right) - b),
                ]
            )
            e = np.ix_(left, right)
            near = 1 / (1 + abs(left[:, None] - right))
            P[e] += near / near.sum() / len(acts)
    P += P.T.copy()
    L = np.diag(P.sum(1)) - P
    return np.array(pairs), np.diag(scale), L * 0.5


def learn(x, y, op, seed):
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
        o = op @ (z @ E + f - y)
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


def features(d, w, s):
    return np.c_[
        w[s + "_rank"],
        w[s + "_score"],
        w[s + "_ref"],
        d.go_mean,
        d.go_var,
        d.go_diff,
        d.go_dev,
        d.miss,
        d.last_err,
        d.history,
        d.recent,
        d.level,
        d["shift"],
        d.slope,
        d.variation,
        d.idx / 486,
    ]


def models(tr, te, w):
    meta = dataset()
    m = meta[meta.person.isin(tr.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(m[["person", "idx"]].to_numpy(), w["tr_idx"])
    y = tr.y.to_numpy()
    target = np.c_[y, y * (m.lead.to_numpy() >= 2)]
    w["pairs"], D, L = graph(tr.person.values, [w["tr_a" + str(b)] for b in B], target)
    x = features(tr, w, "tr")
    z = features(te, w, "te")
    for name, mat in [("pair", 0.25 * D + 0.75 * L), ("point", D)]:
        out = np.zeros((len(x), 4))
        hold = []
        for group in range(3):
            mask = w["tr_group"] != group
            mu = x[mask].mean(0)
            sd = x[mask].std(0).clip(1.0e-6)
            norm = lambda f: ((f - mu) / sd).clip(-3, 3)
            op = csr_matrix(mat[mask][:, mask] / D.diagonal()[mask].sum())
            residual = target[mask] - w["tr_rank"][mask, None]
            preds = []
            for seed in (526, 527):
                net = learn(norm(x[mask]), residual, op, seed)
                for j, a in enumerate([mu, sd, *net]):
                    w[f"{name}_net{group}_{seed}_{j}"] = a
                preds.append(src.base.a.predict(norm(x[~mask]), net))
                hold.append(src.base.a.predict(norm(z), net))
            out[~mask] = np.c_[np.mean(preds, 0), np.std(preds, 0)]
        w["tr_" + name] = out
        w["te_" + name] = np.c_[np.mean(hold, 0), np.std(hold, 0)]


def train(tr, te, w):
    models(tr, te, w)
    for b in B:
        table = np.zeros((4, 2, 43))
        table[:, 1, 0] = 1
        for g in range(4):
            for a, op in enumerate((np.maximum, np.minimum)):
                r = w["tr_rank"][(w["tr_group"] != g) & (w["tr_a" + str(b)] == a)]
                for k in range(1, 43):
                    table[g, a, k] = op(r, table[g, a, k - 1]).mean()
        w["pricepair" + str(b)] = table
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
                if not a and b and name != "late":
                    margin = min(delta - sd) - abs(rank[j] - C[b])
                elif a and h > b and name != "early":
                    margin = min(-delta - sd) - abs(rank[j] - V[h - b])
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


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
