"""Neural approximate policy iteration for budgeted warning decisions.
Training rollouts share the recorded uncontrolled trajectory between actions.
No future test rewards enter a policy. The network estimates future marginal returns only.
"""

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import warnings

K = 13


def price_table(ref):
    v = np.zeros((43, K + 1))
    for h in range(1, 43):
        v[h, 1:] = np.maximum(v[h - 1, :-1] + ref[:, None], v[h - 1, 1:]).mean(0)
    return np.diff(v, axis=1)


def states(d, b, price):
    size = d.groupby("person").person.transform("size").to_numpy()
    h = size - d.groupby("person").cumcount().to_numpy()
    entry = ~(d.person.eq(d.person.shift()) & d.idx.diff().eq(9))
    x = np.c_[
        b,
        h / size,
        h / 42,
        d.history,
        entry,
        d.last_err,
        d.miss,
        d.go_mean,
        d.go_dev,
        d.go_var,
        d.go_diff,
        d.level,
        d.recent,
        d["shift"],
        d.slope,
        d.variation,
    ]
    i, k = np.where(np.arange(1, K + 1)[None, :] < h[:, None])
    k = k + 1
    # Only states reachable from at least one predeclared budget.
    m = (k <= np.rint(0.3 * size[i])) & (k >= np.rint(0.1 * size[i]) - (size[i] - h[i]))
    i = i[m]
    k = k[m]
    c = price[h[i] - 1, k - 1]
    gap = b[i] - c
    old = gap >= 0
    f = np.c_[x[i], k / h[i], k / size[i], c, gap, old]
    return f, i, k, old, h


def evaluate_policy(d, i, k, policy, h):
    """Exact MC Q difference on training episodes if all later actions follow policy."""
    action = np.zeros((len(d), K + 1), bool)
    action[i, k] = policy
    targets = np.zeros_like(action, dtype=float)
    y = d.y.to_numpy()
    for ix in d.groupby("person").indices.values():
        v = np.zeros(K + 1)
        for j in ix[::-1]:
            count = min(h[j], K)
            # Q_t(spend) - Q_t(wait) with the same exogenous successor
            targets[j, 1 : count + 1] = y[j] + v[:count] - v[1 : count + 1]
            if h[j] <= K:
                action[j, h[j]] = True
            v[1 : count + 1] += np.where(
                action[j, 1 : count + 1], targets[j, 1 : count + 1], 0.0
            )
    return targets[i, k]


def learn(x, target, seed):
    net = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="tanh",
        solver="adam",
        batch_size=256,
        learning_rate_init=0.003,
        alpha=0.5,
        max_iter=32,
        tol=0.0,
        n_iter_no_change=40,
        shuffle=True,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        net.fit(x, target)
    return [*net.coefs_, *net.intercepts_]


def predict(x, co):
    a = np.tanh(x @ co[0] + co[3])
    return np.tanh(a @ co[1] + co[4]) @ co[2] + co[5]


def history(d, b):
    # last_err is the observed No-Go outcome in the nine trials just completed.
    mem = np.zeros(len(d))
    idx = d.idx.to_numpy()
    err = d.last_err.to_numpy()
    for ix in d.groupby("person").indices.values():
        for j, t in zip(ix, ix[1:]):
            if idx[t] == idx[j] + 9:
                mem[t] = 0.5 * mem[j] + 0.5 * (err[t] - b[j])
    return mem


def fit(tr, ref):
    price = price_table(ref)
    f, i, k, old, h = states(tr, ref, price)
    mu = f.mean(0)
    sd = f.std(0).clip(1e-6)
    z = ((f - mu) / sd).clip(-3, 3)
    future = tr.y.to_numpy()[i] - evaluate_policy(tr, i, k, old, h)
    soft = ref[i] - evaluate_policy(tr.assign(y=ref), i, k, old, h)
    # Joint training on pathwise marginal values with a common price control variate.
    target = np.c_[soft, future] - f[:, [-3]]
    u = history(tr, ref)[i]
    scale = max(u.std(), 1e-6)
    x = np.c_[z, ((u - u.mean()) / scale).clip(-3, 3)]
    co = learn(x, target, 36)
    base = learn(z, target, 36)
    w = dict(price=price, mu=mu, sd=sd, history=np.array([u.mean(), scale]))
    for j, p in enumerate(co):
        w[f"net{j}"] = p
    for j, p in enumerate(base):
        w[f"nohist{j}"] = p
    return w


def estimates(d, b, w):
    f, i, k, old, h = states(d, b, w["price"])
    z = ((f - w["mu"]) / w["sd"]).clip(-3, 3)
    m, sd = w["history"]
    x = np.c_[z, ((history(d, b)[i] - m) / sd).clip(-3, 3)]
    scores = {}
    for key, data in [("net", x), ("nohist", z)]:
        soft, observed = predict(data, [w[f"{key}{j}"] for j in range(6)]).T
        q = np.full((len(d), K + 1), np.nan)
        q[i, k] = f[:, -2] - (0.08 * soft + 0.02 * observed).clip(-0.005, 0.005)
        scores[key] = q
    return dict(
        main=scores["net"],
        nohist=scores["nohist"],
        free=scores["net"],
        free_nohist=scores["nohist"],
    ), h


def execute(d, b, w, budget, q, mode):
    out = np.zeros(len(d))
    rank = b.copy()
    forced = np.zeros(len(d))
    constrained = not mode.startswith("free")
    for ix in d.groupby("person").indices.values():
        n = len(ix)
        left = old = round(n * budget / 100)
        for t, j in enumerate(ix):
            h = n - t
            price = w["price"][h - 1, old - 1] if old else np.inf
            anchor = bool(old and (old == h or b[j] >= price))
            if left in (0, h):
                take = left == h
                forced[j] = 1
            else:
                v = q[j, left]
                assert np.isfinite(v)
                take = v >= 0
                if constrained:
                    assert 0 <= left - old <= 1
                    if left == old and not anchor:
                        take = False
                    if left > old and anchor:
                        take = True
                c = w["price"][h - 1, left - 1]
                # Keep the baseline score if the choice is unchanged.
                if take != anchor:
                    rank[j] = np.clip(c + v, 0.001, 0.999)
            out[j] = take
            left -= int(take)
            old -= int(anchor)
        assert left == old == 0
    return rank, out, forced


def propose(d, b, w):
    q, h = estimates(d, b, w)
    s = {k: execute(d, b, w, 20, v, k)[0] for k, v in q.items()}
    s["base"] = b
    return s, q
