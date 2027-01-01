"""One-step improvement over the finite-horizon allocator, with no ledger restriction."""

from .state_store import stage
import numpy as np
from . import trajectory as u
from protocol import dataset

a = u.u.a
m = u.u.load("conditional")
MODES = ("main", "mean", "single", "soft", "rank", "initial")


def transfer(tr, te, w):
    p = int(te.person.iat[0])
    with stage("conditional") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        w["init_price"] = a.price_table(w["tr_ref"])
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], old[s + "_idx"])
            acts, _, raw = m.route(d, old, s, "both", 20)
            w[s + "_rank"] = u.u.project(d, w, "teacher", raw, acts, s == "tr")
        np.testing.assert_allclose(w["te_rank"], z["both"], atol=1.0e-12, rtol=0)


def states(d, w, s):
    ref = w[s + "_ref"]
    f, i, k, old, h = a.states(d, ref, w["anchor_price"])
    n = d.groupby("person").person.transform("size").to_numpy()
    B = np.rint(n[i, None] * np.array([0.1, 0.2, 0.3])).astype(int)
    mask = ((B - (n - h)[i, None] <= k[:, None]) & (k[:, None] <= B)).any(1)
    i = i[mask]
    k = k[mask]
    old = old[mask]
    f = f[mask]
    extra = np.c_[
        a.history(d, ref),
        w[s + "_rank"] - ref,
        w[s + "_values"][:, :3],
        w[s + "_review"][:, :3],
    ]
    x = np.c_[f, extra[i]]
    return x, i, k, old, h, f[:, -2]


def labels(d, w, st):
    x, i, k, old, h, gap = st
    metadata = dataset()
    t = metadata[metadata.person.isin(d.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(t[["person", "idx"]].values, w["tr_idx"])
    y = d.y.to_numpy()
    rewards = (y, y * (t.lead.to_numpy() >= 2), w["tr_rank"])
    return np.column_stack(
        [a.evaluate_policy(d.assign(y=v), i, k, old, h) - gap for v in rewards]
    )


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
            o = (z @ E + f - y[ix]) / len(ix)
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


def fit(w, st, ev, y, features=None):
    x, i, k, old, h, gap = st
    test = ev[0]
    if features is not None:
        x, test = features
    group = w["tr_group"][i]
    out = np.zeros((len(i), y.shape[1] * 2))
    hold = []
    for fold in range(3):
        v = group == fold
        train = ~v
        mu = x[train].mean(0)
        sd = x[train].std(0).clip(1e-6)
        z = lambda v: ((v - mu) / sd).clip(-3, 3)
        fits = []
        for seed in (526, 527):
            model = learn(z(x[train]), y[train], i[train], seed)
            for j, param in enumerate([mu, sd, *model]):
                w[f"net{fold}_{seed}_{j}"] = param
            fits.append(a.predict(z(x[v]), model))
            hold.append(a.predict(z(test), model))
        out[v] = np.c_[np.mean(fits, 0), np.std(fits, 0)]
    for s, data, pred in [
        ("tr", st, out),
        ("te", ev, np.c_[np.mean(hold, 0), np.std(hold, 0)]),
    ]:
        _, uix, left, _, hz, adv = data
        Q = np.zeros((len(hz), 14, pred.shape[1] + 2))
        Q[uix, left] = np.c_[np.ones(len(uix)), adv, pred]
        w[s + "_q"] = Q


def train(tr, te, w):
    transfer(tr, te, w)
    st = states(tr, w, "tr")
    ev = states(te, w, "te")
    y = labels(tr, w, st)
    w["targets"] = np.c_[st[1], st[2], y]
    fit(w, st, ev, y)


def decide(v, name):
    ok, gap, hit, tim, soft, sd, ts, ss = v
    assert ok
    direction = 1 if gap < 0 else -1
    gain = direction * (gap + hit)
    timely = direction * (gap + tim)
    margin = {
        "main": min(gain - sd, timely - ts),
        "mean": min(gain, timely),
        "single": gain - sd,
        "soft": direction * (gap + soft) - ss,
    }[name]
    return int((direction > 0) == (margin > 0)), margin


def route(d, w, s, name, budget):
    ref = w[s + "_ref"]
    if name in ("parent", "initial", "rank"):
        act = w[s + "_" + {10: "low", 20: "nominal", 30: "high"}[budget]]
        return act, None, w[s + "_rank"] if name == "rank" else ref
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            if k in (0, h):
                pick, margin = int(k == h), 0.0
            else:
                pick, margin = decide(w[s + "_q"][j, k], name)
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, margin > 0, ref[j], w[s + "_budget"][j], margin]
            out[j] = pick
            k -= pick
        assert k == 0
    return out, trace, w[s + "_rank"]


def candidate(tr, te, ref, b):
    w = u.cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
