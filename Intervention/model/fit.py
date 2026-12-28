"""Re-estimate deferral, stopping and local price calibration on the other 23 subjects."""

from functools import lru_cache
import numpy as np
from protocol import DEV, CACHE
from .common import weights, source, Bellman


def margin(s, v):
    n = len(s)
    left = v.shape[1] - 1
    out = np.full(n, np.inf)
    al = np.zeros(n)
    for i, r in enumerate(s):
        h = n - i
        if not left:
            break
        if h > left:
            out[i] = r - (v[h - 1, left] - v[h - 1, left - 1])
            if out[i] < 0:
                continue
        left -= 1
        al[i] = 1.0
    return out, al


def parts(d, s):
    same = d.person.eq(d.person.shift()) & d.idx.diff().eq(9)
    miss = d.miss.gt(0)
    return dict(
        base=s, ok=same.values, unmarked=~(miss | (same & miss.shift(fill_value=False))).values
    )


def track(d, s, ref):
    tab = {}
    out = np.zeros((len(d), 5))
    for ix in d.groupby("person").indices.values():
        n = len(ix)
        if n not in tab:
            tab[n] = Bellman(ref, n)
        table = tab[n]
        gap, al = margin(s[ix], table)
        h = n - np.arange(n)
        left = al.sum() - np.cumsum(al) + al
        ok = (left > 0) & (left < h)
        out[ix] = np.c_[ok, al, h / n, left / h, np.where(ok, gap, 0)]
    return out


def predict(x, co):
    k = x.shape[1]
    return np.stack([((x - c[:k]) / c[k : 2 * k]).clip(-3, 3) @ c[2 * k : -1] + c[-1] for c in co])


def replay(d, ref):
    assert "y" in d
    st = track(d, ref, ref)
    y = d.y.values
    value = np.zeros(len(d))
    future = np.full(len(d), -1)
    books = {}
    for ix in d.groupby("person").indices.values():
        n = len(ix)
        if n not in books:
            books[n] = Bellman(ref, n)
        for i, j in enumerate(ix):
            if st[j, 0] * st[j, 1] != 1:
                continue
            x = ref[ix].copy()
            x[i] = -1
            dif = margin(x, books[n])[1] - st[ix, 1]
            assert dif[i] == -1 and sum(dif > 0) == 1 and sum(dif < 0) == 1
            later = ix[np.flatnonzero(dif > 0)[0]]
            assert later > j
            value[j] = y[later] - y[j]
            future[j] = later
    return st, value, future


def once(d, gate):
    for ix in d.groupby("person").indices.values():
        gate[ix] &= gate[ix].cumsum(0) <= 1
    return gate


def prices(d, raw, w):
    state = track(d, raw, w["ref_reserve"])
    key = np.zeros((len(d), 3), int)
    for ix in d.groupby("person").indices.values():
        n = len(ix)
        h = n - np.arange(n)
        key[ix] = np.c_[np.full(n, n), h, np.rint(h * state[ix, 3])]
    return state, key


def table(d, old, new):
    tab = np.zeros((43, 43, 10))
    for ix in {len(ix) for ix in d.groupby("person").indices.values()}:
        diff = Bellman(new, ix) - Bellman(old, ix)
        tab[ix, 1 : ix + 1, 1 : diff.shape[1]] = np.diff(diff[:-1], axis=1)
    return tab


def adjust(raw, state, key, tab, local=True):
    delta = tab[tuple(key.T)]
    use = state[:, 0] > 0
    if local:
        use &= np.abs(state[:, 4]) <= 2 * np.abs(delta)
    return raw + use * delta


def solve(x, y, p, group, use, power, person=True):
    co = []
    for drop in [-1, *np.unique(p)]:
        mask = use & (p != drop)
        a0 = x[mask]
        h = y[mask]
        _, g, c = np.unique(group[mask], return_inverse=True, return_counts=True)
        wt = c[g].astype(float) ** (-power)
        if person:
            _, i = np.unique(p[mask], return_inverse=True)
            wt /= np.bincount(i, weights=wt)[i]
        wt /= wt.sum()
        mu = wt @ a0
        sd = np.sqrt(wt @ (a0 - mu) ** 2).clip(0.0001)
        z = ((a0 - mu) / sd).clip(-3, 3)
        beta = np.linalg.solve((z.T * wt) @ z + 0.5 * np.eye(x.shape[1]), (z.T * wt) @ (h - wt @ h))
        co.append(np.r_[mu, sd, beta, wt @ h])
    return np.stack(co)


@lru_cache(None)
def counts(p, j):
    go, bad, rt = source(p)
    with np.load(CACHE / "erp" / f"{p}.npz") as z:
        x = z["erp"].astype(float)
        ms = z["ms"]
    ok = (
        go
        & ~bad
        & np.isfinite(rt)
        & (np.ptp(x[:, 3], axis=1) <= 100)
        & (np.ptp(x[:, :3], axis=2).max(1) <= 150)
    )
    key = ok & (rt * 1000 <= ms[-1]) & (rt * 1000 - 200 >= ms[0])

    def count(u):
        m = u[j - 9 : j].sum()
        return m if m >= 4 and u[: j - 9].sum() >= 16 else 0

    return count(ok), count(key)


def data(d, t, w):
    b = t["base"]
    st = track(d, b, w["ref_timing"])
    ok = (st[:, 1] > 0) & (st[:, 0] > 0)
    pre = np.zeros((len(d), 6))
    for p, ix in d.groupby("person").indices.items():
        go, bad, _ = source(p)
        n = len(ix)
        budget = round(n * 0.2)
        count = hit = miss = 0
        for h, k in enumerate(ix):
            if h:
                l = ix[h - 1]
                j = d.idx.values[l]
                assert j + 9 <= d.idx.values[k]
                err = float(bad[j : j + 9][~go[j : j + 9]].item())
                count += st[l, 1]
                hit += st[l, 1] * err
                miss += (1.0 - st[l, 1]) * err
            pre[k] = (
                budget - count,
                count,
                (hit + 1) / (count + 2),
                (miss + 1) / (h - count + 3),
                count - hit,
                (count + 1) - (h + 1) * budget / n,
            )
    num = np.array([counts(p, j) for p, j in zip(d.person, d.idx)])
    x = np.c_[
        b,
        st[:, 2:],
        pre,
        d.history,
        d.last_err,
        d.miss,
        d.go_mean,
        d.go_dev,
        d.go_var,
        d.go_diff,
        d["shift"],
        d.slope,
        d.level,
        ~t["ok"],
        num,
    ]
    return b, st, x, ok, pre


def prep(d, b, ref, med):
    b, st, x, ok, pre = data(d, parts(d, b), {"ref_timing": ref})
    return d, b, st, x, ok, pre, med, {n: Bellman(ref, n) for n in set(d.groupby("person").size())}


def raw(state, model, curve, price, protect, allowed=None):
    d, b, st, x, ok, pre, med, books = state
    val = predict(x, model).min(0)
    gate = once(d, (ok & (pre[:, -1] > 1e-8) & (val > 0))[:, None])[:, 0] & (
        (med < protect) if allowed is None else allowed
    )
    q = predict(x, curve)[0]
    ans = b - gate * (st[:, 4] + val.clip(0.0001, 0.05))
    for ix in d.groupby("person").indices.values():
        if not gate[ix].any():
            continue
        n = len(ix)
        tab = books[n]
        for i in range(np.flatnonzero(gate[ix]).item() + 1, n):
            k = ix[i]
            if st[k, 1]:
                continue
            h = n - i
            r = int(round(st[k, 3] * h))
            slots = h - r
            if slots == 1:
                break
            want = q[k] >= price[slots - 1]
            cost = tab[h - 1, r + 1] - tab[h - 1, r]
            if want != (b[k] >= cost):
                ans[k] = cost + 0.01 if want else cost - 0.01
            if want:
                break
    return ans


def fit(tr, p):
    """Fit the final head with fixed upstream training references. Never train on p."""
    assert set(tr.person) == set(DEV) - {p}
    ref = weights(p, "timing")["ref"]
    med = weights(p, "corroboration")["med_ref"]
    left = prep(tr, ref, ref, med)
    _, b, st, x, ok, *_ = left
    _, h, group = replay(tr, ref)
    q = tr.person.values
    wait = st[:, 1] == 0
    model = solve(x, h, q, group, ok, 1, True)
    curve = solve(x, tr.y.values - tr.history.values, q, np.arange(len(q)), wait, 0, True)[:1]
    samples = predict(x, curve)[0][wait]
    value = np.zeros(43)
    value[1] = samples.mean()
    for r in range(2, 43):
        value[r] = np.maximum(samples, value[r - 1]).mean()
    threshold = np.median(med)
    candidate = raw(left, model, curve, value, threshold)
    state, lookup = prices(tr, candidate, {"ref_reserve": ref})
    price = candidate
    for _ in range(3):
        tab = table(tr, ref, price)
        price = adjust(candidate, state, lookup, tab)
    return dict(
        ref=price,
        post_0=model,
        predict_0=curve,
        value_stop=value[:, None],
        protect_guard=np.array([threshold]),
        price_new_0=tab,
    )
