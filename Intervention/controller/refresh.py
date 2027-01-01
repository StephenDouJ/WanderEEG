"""Refresh the high-level action value with out-of-group stopping returns."""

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


def fit(tr, ref, w):
    design = []
    indices = []
    last = []
    default = []
    for budget in (10, 20, 30):
        x, old, slots, _, release, _, _ = paths(tr, ref, w, budget)
        idx = np.flatnonzero(~old)
        design.append(x[idx])
        indices.append(idx)
        last.append(slots[idx] == 1)
        default.append(release[idx])
    f = np.vstack(design)
    i = np.concatenate(indices)
    last = np.concatenate(last)
    act = np.concatenate(default)
    carry = tr.person.to_numpy()[i]
    assert last[-1] and np.all((carry[1:] == carry[:-1]) | last[:-1])
    mu = f.mean(0)
    sd = f.std(0).clip(1e-6)
    w.update(qmu=mu, qsd=sd)
    z = ((f - mu) / sd).clip(-3, 3)
    y = tr.y.to_numpy()[i]
    for step in (1, 2):
        # Q(wait) returns the first later stop reward, never passing an episode end.
        future = np.zeros(len(i))
        v = 0.0
        for j in range(len(i) - 1, -1, -1):
            if not last[j]:
                future[j] = v
            if act[j]:
                v = y[j]
        co = a.learn(z[~last], np.c_[y, future][~last], 36 + step)
        for r, p in enumerate(co):
            w[f"critic{step}_{r}"] = p
        now, wait = a.predict(z, co).T
        act = last | (0.75 * (ref[i] - f[:, -1]) + 0.25 * (now - wait) >= 0)
    return w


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


def refresh(tr, ref, w, trace, group, features):
    dest = np.full(len(trace), -1)
    for g in range(3):
        held = group == g
        train = tr[~held].reset_index(drop=True)
        val = tr[held].reset_index(drop=True)
        assert not set(train.person).intersection(val.person)
        inner = stop.fit(train, ref[~held], dict(price=w["price"]))
        critic = fit(train, ref[~held], dict(w, **inner))
        ii = np.flatnonzero(held)
        for budget in (10, 20, 30):
            x, old, slots, _, release, _, _ = paths(val, ref[held], critic, budget)
            new = (~old) & ((slots == 1) | (choices(x, critic)["early"] >= 0))
            mapping = {}
            for ix in val.groupby("person").indices.values():
                end = alt = None
                for j in ix[::-1]:
                    if release[j]:
                        end = ii[j]
                    if new[j]:
                        alt = ii[j]
                    if old[j] and slots[j]:
                        assert ii[j] < alt <= end
                        mapping[ii[j]] = (end, alt)
            for m in np.flatnonzero((trace[:, 1] == budget) & (trace[:, 2] == g)):
                end, alt = mapping[trace[m, 0]]
                assert end == trace[m, 4]
                dest[m] = alt
    assert np.all(dest >= 0)
    y = tr.y.to_numpy()
    targets = y[dest] - y[trace[:, 0]]
    u = ((features - w["crossmu"]) / w["crosssd"]).clip(-3, 3)
    co = a.learn(u, targets, 36)
    for i, p in enumerate(co):
        w[f"new{i}"] = p
    w["refresh"] = np.c_[trace, dest, targets]


def roll(d, b, w, budget):
    x, old, slots, move, release, c, k = paths(d, b, w, budget)
    oldgain, single = values(x, w)
    u = ((x - w["crossmu"]) / w["crosssd"]).clip(-3, 3)
    updated = a.predict(u, [w[f"new{i}"] for i in range(6)]).ravel()
    adj, n = online(d, old, slots, release, oldgain)
    basecost = 0.02 + np.maximum(0, b - c) + 0.5 * abs(oldgain - single)
    lo, hi = w["iqr"]
    eligible = (b - c >= lo) & (b - c <= hi)
    results = {}
    st = choices(x, w)
    for key, weight in [
        ("main", 0.5),
        ("full", 1),
        ("fixed", 0),
        ("wide", 0.5),
        ("oldstop", 0.5),
    ]:
        adv = oldgain + weight * (updated - oldgain) + adj - basecost
        stopval = st["original" if key == "oldstop" else "early"]
        out, status = execute(
            d, old, slots, (eligible | (key == "wide")) & (adv > 0), stopval
        )
        results[key] = (
            out,
            np.c_[
                status, adv, old, slots, c, release, eligible, stopval, oldgain, updated
            ],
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


def project(b, act, limits, price):
    j, t, s = limits
    cost = price[t, s]
    out = b.copy()
    out[j] = np.where(
        act[j] > 0, np.maximum(b[j], cost + 0.0001), np.minimum(b[j], cost - 0.0001)
    )
    return out


def scores(d, b, w, fit=False):
    teacher = roll(d, b, w, 20)
    out = dict(base=b)
    for key, (act, st) in teacher.items():
        limits = bounds(d, act)
        if fit:
            p = w["price"]
            for it in range(60):
                estimate = project(b, act, limits, p)
                updated = a.price_table(estimate)
                if np.max(abs(p - updated)) < 1e-9:
                    break
                if it < 59:
                    p = updated
            assert np.max(abs(p - updated)) < 1e-7
            w["cal_" + key] = p
            w["steps_" + key] = np.array(it + 1)
        out[key] = project(b, act, limits, w["cal_" + key])
    return out, teacher
