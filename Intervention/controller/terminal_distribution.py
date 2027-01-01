"""Distributional valuation of terminal exchanges, with separate early-warning returns."""

from .state_store import stage
import numpy as np
from . import trajectory as u

base = u.u.load("terminal")
src = base.src
B = base.B
MODES = ("main", "mean", "mode", "joint", "hits", "duration", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert p not in set(tr.person) and "y" not in te and "lead" not in te
    with stage("terminal") as z:
        w = {
            k[4:]: z[k]
            for k in z.files
            if k.startswith(
                ("fit_tr_", "fit_te_", "fit_net_tr", "fit_net_te", "fit_returns")
            )
        }
    for s, d in [("tr", tr), ("te", te)]:
        np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
    return w


def prob(x):
    x = x.reshape(-1, 2, 3)
    e = np.exp(x - x.max(2, keepdims=True))
    return (e / e.sum(2, keepdims=True)).reshape(-1, 6)


def learn(x, y, idx, seed):
    # Per-window cyclic sampling prevents long horizons from dominating minibatches.
    rng = np.random.default_rng(seed)
    _, first, n = np.unique(idx, return_index=True, return_counts=True)
    assert np.all(idx[:-1] <= idx[1:]) and n.max() <= 32
    offset = rng.integers(n)
    sizes = [x.shape[1], 32, 16, y.shape[1]]
    p = []
    for l, r in zip(sizes, sizes[1:]):
        p.extend([rng.normal(0, np.sqrt(2 / (l + r)), (l, r)), np.zeros(r)])
    m = [np.zeros_like(k) for k in p]
    v = [k.copy() for k in m]
    t = 0
    for epoch in range(32):
        rows = first + (offset + epoch) % n
        for ix in np.array_split(rng.permutation(rows), 3):
            t += 1
            A, b, C, d, E, f = p
            h = np.tanh(x[ix] @ A + b)
            z = np.tanh(h @ C + d)
            o = (prob(z @ E + f) - y[ix]) / len(ix)
            r = (o @ E.T) * (1 - z * z)
            q = (r @ C.T) * (1 - h * h)
            for j, g in enumerate(
                (x[ix].T @ q, q.sum(0), h.T @ r, r.sum(0), z.T @ o, o.sum(0))
            ):
                if j % 2 == 0:
                    g = g + 0.002 * p[j]
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                p[j] -= (
                    0.003
                    * m[j]
                    / (1 - 0.9**t)
                    / (np.sqrt(v[j] / (1 - 0.999**t)) + 1.0e-8)
                )
    return [*p[::2], *p[1::2]]


def train(tr, te, w):
    y = np.eye(3)[1 + w["returns"][:, :2].astype(int)].reshape(-1, 6)
    i, k, b = w["tr_map"].T
    idx = i * 3 + b // 10 - 1
    x = w["tr_interval_features"]
    z = w["te_interval_features"]
    out = np.zeros((len(x), 12))
    hold = []

    def pack(pred):
        score = np.array(pred)
        gain = score[:, :, [2, 5]] - score[:, :, [0, 3]]
        return np.c_[score.mean(0), gain.std(0), gain.min(0), gain.mean(0)]

    for g in range(3):
        mask = w["tr_group"][i] != g
        mu = x[mask].mean(0)
        sd = x[mask].std(0).clip(1e-6)
        norm = lambda f: ((f - mu) / sd).clip(-3, 3)
        pred = []
        for seed in (526, 527):
            net = learn(norm(x[mask]), y[mask], idx[mask], seed)
            for j, a in enumerate([mu, sd, *net]):
                w[f"cat_net{g}_{seed}_{j}"] = a
            pred.append(prob(src.base.a.predict(norm(x[~mask]), net)))
            hold.append(prob(src.base.a.predict(norm(z), net)))
        out[~mask] = pack(pred)
    w["tr_cat"] = out
    w["te_cat"] = pack(hold)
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
    q = w[s + "_cat"][row]
    margin = q[10:] - q[6:8]
    if name == "mean":
        return min(q[10:])
    if name == "mode":
        return min(q[2] - max(q[0:2]), q[5] - max(q[3:5]))
    if name == "joint":
        return min(min(margin), base.propose(w, s, j, budget, "unrestricted"))
    if name == "hits":
        return margin[0]
    if name == "duration":
        return margin[1]
    return min(margin)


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
