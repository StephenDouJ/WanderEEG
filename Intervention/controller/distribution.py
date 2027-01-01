"""Distributional action value for deferring one original alert."""

from .state_store import load
import numpy as np

prior = load("protection")
a = prior.a


def inputs(d, b, w, budget):
    active, st = prior.roll(d, b, w, budget)["main"]
    used = active.copy()
    slots = active.astype(int)
    for ix in d.groupby("person").indices.values():
        used[ix] = active[ix].cumsum() - active[ix]
        slots[ix] = (
            len(ix) - np.arange(len(ix)) - round(len(ix) * budget / 100) + used[ix]
        )
    # Only past decisions, the current snapshot and the original score are available.
    f = np.c_[
        prior.context(d, b),
        d.go_diff,
        d.miss,
        st[:, 1],
        st[:, 4],
        st[:, 7],
        st[:, 8],
        used,
        slots,
    ]
    return active, f, (active > 0) & (used > 0) & (slots > 0), slots


def fit(d, b, w):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier

    fits = [inputs(d, b, w, v) for v in (10, 20, 30)]
    idle = np.concatenate([b[act == 0] for act, _, _, _ in fits])
    price = np.zeros(43)
    for h in range(1, 43):
        price[h] = np.maximum(price[h - 1], idle).mean()
    w["optprice"] = price
    x = []
    y = []
    labels = d.y.to_numpy()
    for act, f, legal, s in fits:
        for ix in d.groupby("person").indices.values():
            end = None
            for j in ix[::-1]:
                if not act[j] and b[j] >= price[s[j] - 1]:
                    end = j
                if legal[j]:
                    assert end > j
                    x.append(f[j])
                    y.append(2 * labels[j] + labels[end])
    x = np.array(x)
    y = np.array(y)
    mu = x.mean(0)
    sd = x.std(0).clip(1e-6)
    z = ((x - mu) / sd).clip(-3, 3)
    w.update(jmean=mu, jstd=sd, jcounts=np.bincount(y))
    clf = MLPClassifier(
        hidden_layer_sizes=(24, 12),
        activation="tanh",
        alpha=1.0,
        max_iter=32,
        learning_rate_init=0.003,
        random_state=36,
        batch_size=128,
        tol=0.0,
        n_iter_no_change=40,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(z, y)
    assert np.array_equal(clf.classes_, np.arange(4))
    for i, co in enumerate([*clf.coefs_, *clf.intercepts_]):
        w[f"joint{i}"] = co
    for i, co in enumerate(a.learn(z, np.c_[y // 2, y % 2], 36)):
        w[f"twin{i}"] = co


def apply(d, active, select, release):
    out = active.copy()
    for ix in d.groupby("person").indices.values():
        held = False
        for j in ix:
            if not held and select[j]:
                held = True
                out[j] = 0
            elif held and not active[j] and release[j]:
                held = False
                out[j] = 1
        assert not held
    return out


def roll(d, b, w, budget):
    act, f, legal, s = inputs(d, b, w, budget)
    z = ((f - w["jmean"]) / w["jstd"]).clip(-3, 3)
    p = a.predict(z, [w[f"joint{i}"] for i in range(6)])
    p = np.exp(p - p.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    now, next_ = a.predict(z, [w[f"twin{i}"] for i in range(6)]).T
    gain = p[:, 1] - 1.5 * p[:, 2]
    when = b >= w["optprice"][np.maximum(s - 1, 0)]
    r = {"parent": (act, f)}
    for key, value in [
        ("main", gain),
        ("equal", p[:, 1] - p[:, 2]),
        ("marginal", next_ - now),
        ("next", gain),
    ]:
        out = apply(d, act, legal & (value > 0.05), when | (key == "next"))
        r[key] = (out, np.c_[out - act, value, p, s, legal, when])
    return r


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
