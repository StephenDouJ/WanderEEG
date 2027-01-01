"""Estimate separate deferral-loss risk on training option rollouts."""

from .state_store import load
import numpy as np

a = load("reserve")


def context(d, b):
    return np.c_[
        b,
        a.history(d, b),
        d.history,
        d.last_err,
        d.go_dev,
        d.go_var,
        d.level,
        d["shift"],
        d.variation,
    ]


def paths(d, b, w, budget):
    q = a.estimates(d, b, w)[0]["main"]
    h = np.zeros(len(b), int)
    k = h.copy()
    old = np.zeros(len(b), bool)
    price = np.zeros(len(b))
    move = b.copy()
    for ix in d.groupby("person").indices.values():
        n = len(ix)
        left = round(n * budget / 100)
        for t, j in enumerate(ix):
            h[j] = n - t
            k[j] = left
            if left:
                c = w["price"][n - t - 1, left - 1]
                price[j] = c
                old[j] = left == n - t or b[j] >= c
                if old[j] and left < n - t:
                    move[j] = c + q[j, left]
                left -= int(old[j])
    slots = h - k
    x = np.c_[context(d, b), slots, h, np.full(len(d), budget)]
    z = ((x - w["stop_mu"]) / w["stop_sd"]).clip(-3, 3)
    co = [w[f"stop_2_{r}"] for r in range(6)]
    limit = w["stop_v"][np.maximum(slots - 1, 0)] + 0.5 * a.predict(z, co).ravel().clip(
        -0.1, 0.1
    )
    release = (~old) & ((slots == 1) | (b >= limit))
    return np.c_[x, price, b - price, limit], old, slots, move, release, price, k


stop = load("stopping")


def values(x, w):
    z = ((x - w["optmu"]) / w["optsd"]).clip(-3, 3)
    single = a.predict(z, [w[f"opt_{i}"] for i in range(6)]).ravel()
    u = ((x - w["crossmu"]) / w["crosssd"]).clip(-3, 3)
    gain = a.predict(u, [w[f"cross{i}"] for i in range(6)]).ravel()
    return gain, single


def online(d, old, slots, release, gain):
    # Track all hypothetical postponements independently of the actual policy.
    # The next contiguous window reveals the previous No-Go outcome, never the current one.
    adj = np.zeros(len(d))
    count = np.zeros(len(d))
    idx = d.idx.to_numpy()
    prev = d.last_err.to_numpy()
    for ix in d.groupby("person").indices.values():
        batch = []
        n = 0
        error = 0.0
        for j, t in zip(ix, ix[1:]):
            seen = idx[t] - idx[j] == 9
            if old[j] and slots[j] and seen:
                batch.append(prev[t] + gain[j])
            if release[j] and batch:
                if seen:
                    error += prev[t] - np.mean(batch)
                    n += 1
                batch = []
            adj[t] = error / (8 + n)
            count[t] = n
    return adj, count


def choices(x, w):
    z = ((x - w["qmu"]) / w["qsd"]).clip(-3, 3)
    prior = x[:, 0] - x[:, -1]

    def diff(s):
        now, wait = a.predict(z, [w[f"critic{s}_{r}"] for r in range(6)]).T
        return now - wait

    adv = diff(2)
    return dict(
        main=0.75 * prior + 0.25 * adv,
        first=0.75 * prior + 0.25 * diff(1),
        full=adv,
        original=prior,
        early=np.maximum(prior, 0.75 * prior + 0.25 * adv),
    )


def execute(d, old, slots, select, stop):
    status = np.zeros(len(d))
    out = old.astype(float)
    for ix in d.groupby("person").indices.values():
        active = False
        for j in ix:
            if not active and old[j] and slots[j] and select[j]:
                active = True
                out[j] = 0
                status[j] = -1
            elif active and not old[j] and (slots[j] == 1 or stop[j] >= 0):
                active = False
                out[j] = 1
                status[j] = 1
        assert not active
    return out, status


def fit_cost(tr, w, f, t):
    from sklearn.neural_network import MLPClassifier
    from sklearn.exceptions import ConvergenceWarning
    import warnings

    target = (t[:, 8] < 0).astype(int)
    z = ((f - w["crossmu"]) / w["crosssd"]).clip(-3, 3)
    model = MLPClassifier(
        hidden_layer_sizes=(24, 12),
        alpha=1.0,
        activation="tanh",
        learning_rate_init=0.003,
        max_iter=32,
        random_state=36,
        batch_size=128,
        n_iter_no_change=40,
        tol=0.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(z, target)
    for i, p in enumerate([*model.coefs_, *model.intercepts_]):
        w[f"cost{i}"] = p
    w["bounds"] = np.quantile(model.predict_proba(z)[:, 1], [0.25, 0.5])


def extend(d, parent, mark, old, slots, stop, select):
    # Protect the currently deployed margin trajectory. Permit one extra reservation.
    out = parent.copy()
    log = np.zeros(len(d))
    for ix in d.groupby("person").indices.values():
        active = False
        held = False
        for j in ix:
            waits = slots[j] - int(held)
            if (
                not active
                and not held
                and old[j]
                and parent[j]
                and waits > 1
                and select[j]
            ):
                active = True
                out[j] = 0
                log[j] = -1
            elif (
                active
                and not parent[j]
                and (waits == 1 or (not old[j] and not held and stop[j] >= 0))
            ):
                active = False
                out[j] = 1
                log[j] = 1
            if mark[j]:
                held = mark[j] < 0
        assert not active and not held
    return out, log


def roll(d, b, w, budget):
    x, old, slots, move, release, c, k = paths(d, b, w, budget)
    oldgain, single = values(x, w)
    u = ((x - w["crossmu"]) / w["crosssd"]).clip(-3, 3)
    updated = a.predict(u, [w[f"new{i}"] for i in range(6)]).ravel()
    adj, n = online(d, old, slots, release, oldgain)
    basecost = 0.02 + np.maximum(0, b - c) + 0.5 * abs(oldgain - single)
    lo, hi = w["iqr"]
    eligible = (b - c >= lo) & (b - c <= hi)
    adv = oldgain + (updated - oldgain) + adj - basecost
    stopval = choices(x, w)["early"]
    parent, mark = execute(d, old, slots, eligible & (adv > 0), stopval)
    loss = 1 / (1 + np.exp(-a.predict(u, [w[f"cost{i}"] for i in range(6)]).ravel()))
    extra = (~eligible) & (adv > 0)
    results = {}
    for key, limit in [
        ("main", w["bounds"][0]),
        ("median", w["bounds"][1]),
        ("free", 1.0),
        ("parent", -1.0),
    ]:
        out, status = extend(
            d, parent, mark, old, slots, stopval, extra & (loss <= limit)
        )
        results[key] = (
            out,
            np.c_[status, adv, old, slots, c, release, eligible, stopval, loss, mark],
        )
    return results


def bounds(d, action):
    # A sequential scan, using only the known horizon and actions strictly before t.
    h = np.zeros(len(d), int)
    k = h.copy()
    for ix in d.groupby("person").indices.values():
        h[ix] = np.arange(len(ix), 0, -1)
        k[ix] = round(0.2 * len(ix)) - np.r_[0, np.cumsum(action[ix][:-1])].astype(int)
    assert np.all((k >= 0) & (k <= h))
    j = np.flatnonzero((k > 0) & (k < h))
    return j, h[j] - 1, k[j] - 1


def project(b, act, limits, price, tau):
    j, t, s = limits
    cost = price[t, s]
    out = b.copy()
    if tau == 0:
        out[j] = np.where(
            act[j] > 0, np.maximum(b[j], cost + 0.0001), np.minimum(b[j], cost - 0.0001)
        )
    else:
        side = 2 * act[j] - 1
        out[j] = cost + side * (
            0.0001 + tau * np.logaddexp(0, (side * (b[j] - cost) - 0.0001) / tau)
        )
    return out


def scores(d, b, w, fit=False):
    teacher = roll(d, b, w, 20)
    out = dict(base=b)
    for key, (act, st) in teacher.items():
        tau = w["tau"]
        limits = bounds(d, act)
        if fit:
            p = w["price"]
            for it in range(60):
                estimate = project(b, act, limits, p, tau)
                updated = a.price_table(estimate)
                if np.max(abs(p - updated)) < 1e-9:
                    break
                if it < 59:
                    p = updated
            assert np.max(abs(p - updated)) < 1e-7
            w["cal_" + key] = p
            w["steps_" + key] = np.array(it + 1)
        out[key] = project(b, act, limits, w["cal_" + key], tau)
    return out, teacher
