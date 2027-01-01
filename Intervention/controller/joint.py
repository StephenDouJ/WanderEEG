"""Four-outcome critic for present and displaced hits (00, 01, 10, 11)."""

from .state_store import stage
import numpy as np
from . import state as u

MODES = ("main", "raw", "plain", "early", "late", "initial")


def dataset(d, w, s):
    q = w[s + "_main"]
    score = w[s + "_rank493"]
    xs = []
    js = []
    ys = []
    active = []
    if s == "tr":
        y = d.y.to_numpy()
    for ix in d.groupby("person").indices.values():
        # V[t,k] uses actual hits along the continuation, labels for training only.
        n = len(ix)
        if s == "tr":
            V = np.zeros((n + 1, round(0.30 * n) + 1))
            for t in reversed(range(n)):
                j = ix[t]
                for k in range(1, min(n - t, V.shape[1] - 1) + 1):
                    a = u.at(q, j, k, n - t)
                    V[t, k] = a * y[j] + V[t + 1, k - a]
        budgets = {b: round(n * b / 100) for b in [10, 20, 30]}
        for t, j in enumerate(ix):
            h = n - t
            nominal = budgets[20]
            for k in sorted(set(budgets.values())):
                if not 0 < k < h or (s == "te" and k != nominal):
                    continue
                xs.append(
                    [
                        k / h,
                        h / n,
                        k / n,
                        1 / k,
                        1 / (h - k),
                        q[j, k],
                        score[j],
                        score[j] - w[s + "_rank486"][j],
                    ]
                )
                js.append(j)
                active.append(k == nominal)
                if s == "tr":
                    ys.append([y[j], V[t + 1, k] - V[t + 1, k - 1]])
            for b, k in budgets.items():
                budgets[b] -= u.at(q, j, k, h)
    j = np.array(js, int)
    values = np.c_[
        d.go_dev,
        d.go_diff,
        d.go_var,
        d.miss,
        d.last_err,
        d.history,
        d.level,
        d.recent,
        d["shift"],
        d.slope,
        d.variation,
    ]
    x = np.c_[np.array(xs).reshape(-1, 8), values[j]]
    return j, np.array(active, bool), x, np.array(ys)


def forward(x, offset, net):
    a, b, c, d, e, f = net
    h = np.tanh(x @ a + b)
    g = np.tanh(h @ c + d)
    v = g @ e + f + offset
    prob = np.exp(v - v.max(axis=1, keepdims=True))
    return h, g, prob / prob.sum(axis=1, keepdims=True)


def fit(x, truth, offset, seed):
    gen = np.random.default_rng(seed)
    net = []
    for i, j in [(x.shape[1], 32), (32, 16), (16, 4)]:
        net.extend([gen.normal(0, 1 / np.sqrt(i), (i, j)), np.zeros(j)])
    mom = [np.zeros_like(a) for a in net]
    var = [a.copy() for a in mom]
    for t in range(1, 81):
        h, g, p = forward(x, offset, net)
        dv = (p - truth) / len(x)
        dg = (dv @ net[4].T) * (1 - g * g)
        dh = (dg @ net[2].T) * (1 - h * h)
        grads = [x.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dv, dv.sum(0)]
        for i, grad in enumerate(grads):
            if i % 2 == 0:
                grad += 0.001 * net[i]
            mom[i] = 0.9 * mom[i] + 0.1 * grad
            var[i] = 0.999 * var[i] + 0.001 * grad**2
            net[i] -= (
                0.005
                * (mom[i] / (1 - 0.9**t))
                / (np.sqrt(var[i] / (1 - 0.999**t)) + 1.0e-8)
            )
    return net


def summarize(probs):
    q = np.array(probs)
    a = q[:, :, 2] + q[:, :, 3]
    b = q[:, :, 1] + q[:, :, 3]
    return np.c_[a.mean(0), b.mean(0), (a - b).std(0), q.mean(0)]


def train(tr, te, w):
    j, mid, x, y = dataset(tr, w, "tr")
    jt, _, test, _ = dataset(te, w, "te")
    groups = np.array_split(
        np.random.default_rng(497).permutation(tr.person.unique()), 3
    )
    out = np.zeros((len(tr), 7))
    heldscore = []
    for i, group in enumerate(groups):
        held = np.isin(tr.person.to_numpy()[j], group)
        m = ~held
        v = held & mid
        mu = x[m].mean(0)
        sd = x[m].std(0).clip(1e-7)
        z = lambda X: ((X - mu) / sd).clip(-3, 3)
        side = (x[:, 5] >= 0).astype(int)
        testside = (test[:, 5] >= 0).astype(int)
        assert np.isin(y, [0, 1]).all()
        truth = np.eye(4)[(2 * y[:, 0] + y[:, 1]).astype(int)]
        mass = np.stack([truth[m & (side == s)].sum(0) + 1 for s in range(2)])
        offset = np.log(mass / mass.sum(1, keepdims=True))
        w[f"prior{i}"] = offset
        a = []
        b = []
        for seed in [497, 498]:
            net = fit(z(x[m]), truth[m], offset[side[m]], seed)
            for t, c in enumerate([mu, sd, *net]):
                w[f"net{i}_{seed}_{t}"] = c
            a.append(forward(z(x[v]), offset[side[v]], net)[2])
            b.append(forward(z(test), offset[testside], net)[2])
        out[j[v]] = summarize(a)
        heldscore.extend(b)
    w["tr_values"] = out
    w["te_values"] = np.zeros((len(te), 7))
    w["te_values"][jt] = summarize(heldscore)
    w["target_stats"] = np.array(
        [len(y), sum(mid), y[:, 1].min(), y[:, 1].max(), y[:, 1].mean()]
    )


def route(d, w, s, name, budget):
    q = w[s + "_main"]
    score = w[s + "_ref"] if name == "parent" else w[s + "_rank493"]
    vals = w[s + "_values"]
    use = name in ("raw", "early", "late", "plain") or (
        name == "main" and w["enabled"].item()
    )
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            usual = u.at(q, j, k, h)
            shadow = u.at(q, j, r, h)
            pick = usual
            margin = 0.0
            if name != "parent":
                if budget != 20:
                    pick = int(w[s + ("_low" if budget == 10 else "_high")][j])
                elif use and k == r and 0 < k < h:
                    now, wait, disagree = vals[j, :3]
                    margin = (1 - 2 * usual) * (now - wait) - abs(q[j, k])
                    if name != "plain":
                        margin -= disagree
                    allowed = (name != "early" or not usual) and (
                        name != "late" or usual
                    )
                    if allowed and margin > 0:
                        pick = 1 - usual
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, pick != usual, score[j], r, margin]
            out[j] = pick
            k -= pick
            r -= shadow
        assert k == r == 0
    return out, trace, score


def calibrate(tr, w):
    base = route(tr, w, "tr", "parent", 20)[0]
    proposal = route(tr, w, "tr", "raw", 20)[0]
    diff = proposal - base
    y = tr.y.to_numpy()
    items = []
    for ix in tr.groupby("person").indices.values():
        delta = diff[ix]
        items.append(
            [
                sum(delta > 0),
                sum(y[ix][delta > 0]),
                sum(y[ix][delta < 0]),
                y[ix] @ delta,
            ]
        )
    w["inner"] = np.array(items)
    w["enabled"] = np.array(y @ diff > 0)


def cache(tr, te, ref):
    w = u.inputs(tr, te, ref)
    p = int(te.person.iloc[0])
    with stage("regularized") as z:
        for s, key in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank486"] = z[key]
            for x in ["low", "high"]:
                w[s + "_" + x] = z["fit_" + s + "_" + x]
    with stage("delayed_rank") as z:
        for s, key in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank493"] = z[key]
    return w


def candidate(tr, te, ref, b):
    w = cache(tr, te, ref)
    train(tr, te, w)
    calibrate(tr, w)
    return u.run(tr, te, ref, b, w, route, MODES)
