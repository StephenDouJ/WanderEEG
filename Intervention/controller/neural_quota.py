"""Neural quota-value and future order-statistic critics must both agree."""

from .state_store import load
from protocol import CACHE
from functools import lru_cache
import numpy as np

from model.common import source
from protocol import DEV

branch = load("idle")
parent = branch.parent
a = parent.a


@lru_cache(None)
def scalp(p):
    assert p in DEV
    return np.load(CACHE / "signals" / f"{p}.npy", mmap_mode="r")


def group(p, j):
    go, bad, rt = source(p)
    sl = slice(j - 9, j)
    x = scalp(p)[sl].astype(float)
    clean = np.ptp(x, axis=2).max(1) < 180
    keep = go[sl] & ~bad[sl] & clean & np.isfinite(rt[sl])
    ng = ~go[sl]
    assert ng.sum() == 1
    return x, keep, ng, rt[sl], bool(clean[ng][0] and keep.sum() >= 4)


@lru_cache(None)
def event(p, j):
    x, _, _, rt, _ = group(p, j)
    go, bad, _ = source(p)
    keep = (go & ~bad)[j - 9 : j] & np.isfinite(rt)
    t = (2 * np.arange(360) - 205) / 512.0
    blocks = []
    observed = 0
    for ch in ([13, 14, 15, 16, 17], [7, 31, 22], [4, 30, 25]):
        u = x[:, ch]
        m = keep & (np.ptp(u, axis=2).max(1) < 180)
        n = int(m.sum())
        if n < 4:
            blocks.extend(np.zeros(16))
            continue
        observed += 1
        for lo in (-0.375, 0.04):
            z = (t >= lo) & (t < lo + 0.375)
            q = u[m][:, :, z]
            q -= q.mean(2, keepdims=True)
            f = np.array([6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0])
            v = (q * np.hanning(z.sum())) @ np.exp(-2j * np.pi * t[z, None] * f)
            unit = v / np.abs(v).clip(1e-8)
            ppc = (np.abs(unit.sum(0)) ** 2 - n) / (n * (n - 1))
            amp = np.log(np.abs(v).clip(1.0e-6)).mean((0, 1))
            design = np.c_[np.ones(len(f)), np.log(f)]
            resid = amp - design @ np.linalg.lstsq(design, amp, rcond=None)[0]
            blocks.extend(np.r_[ppc.mean(0)[:4], resid[:4]] * np.sqrt(n / 8))
    power = np.array(blocks).reshape(6, 8)[:, 4:].ravel()
    lag = []
    for lo in (-0.375, 0.04):
        z = (t >= lo) & (t < lo + 0.375)
        ch = ([13, 14, 15, 16, 17], [7, 31, 22], [4, 30, 25])
        u = np.stack([x[:, c].mean(1) for c in ch], axis=1)[:, :, z]
        u -= u.mean(2, keepdims=True)
        f = np.array([6.0, 10.0, 16.0, 22.0])
        ft = (u * np.hanning(z.sum())) @ np.exp(-2j * np.pi * t[z, None] * f)
        for r, s in [(0, 1), (0, 2), (1, 2)]:
            m = keep & (np.ptp(u[:, [r, s]], axis=2).max(1) < 150)
            v = (ft[m, r] * ft[m, s].conj()).imag
            lag.extend(
                v.sum(0) / np.abs(v).sum(0).clip(1e-7) * np.sqrt(m.sum() / 8)
                if m.sum() >= 4
                else np.zeros(4)
            )
    slow = []
    for ch in ([13, 14, 15, 16, 17], [7, 31, 22], [4, 30, 25]):
        u = x[:, ch]
        m = keep & (np.ptp(u, axis=2).max(1) < 180)
        if m.sum() < 4:
            slow.extend(np.zeros(8))
            continue
        r = u[m].mean(1).reshape(m.sum(), 12, 30).mean(2)
        r -= np.median(r, axis=0)
        for a0 in (r[:, :6], r[:, 6:]):
            down = -a0.min(1)
            span = np.ptp(a0, 1)
            rise = a0[:, -1] + down
            slow.extend([np.median(span), np.max(span), down.max(), rise.max()])
    return np.r_[lag, power, slow], observed >= 2


def matrix(d):
    x, valid = zip(*(event(p, j) for p, j in zip(d.person, d.idx)))
    v = d.last_err.to_numpy()
    speed = d.go_mean.to_numpy()
    u = np.c_[
        speed,
        speed**2,
        d.go_dev,
        d.go_diff,
        d.go_var,
        d.miss,
        v,
        v * speed,
        v * d.go_dev,
    ]
    return np.array(x), np.array(valid), u


def center(x, ixs):
    z = x.copy()
    for ix in ixs:
        if len(ix):
            z[ix] -= x[ix].mean(0)
    return z


def residual(x, u, good, idx, w, fit):
    if fit:
        w["um"] = u[good].mean(0)
        w["us"] = u[good].std(0).clip(1e-7)
        w["xm"] = x[good].mean(0)
        w["xs"] = x[good].std(0).clip(1e-7)
    u = ((u - w["um"]) / w["us"]).clip(-3, 3)
    z = ((x - w["xm"]) / w["xs"]).clip(-3, 3)
    if fit:
        U = center(u, idx)[good]
        Z = center(z, idx)[good]
        w["ortho"] = np.linalg.solve(U.T @ U + np.eye(U.shape[1]), U.T @ Z)
    return (z - u @ w["ortho"]) * good[:, None], z * good[:, None]


def crossfit(z, idx, y, name, w):
    # Closed-form deletion of the entire participant block from ridge regression.
    x = center(z, idx)
    r = center(y, idx)
    A = x.T @ x + np.eye(x.shape[1]) * len(z)
    inv = np.linalg.inv(A)
    beta = w[name + "beta"] = inv @ (x.T @ r)
    pred = np.zeros(len(z))
    for ix in idx:
        if not len(ix):
            continue
        m = x[ix]
        v = inv @ m.T
        minus = beta - v @ np.linalg.solve(np.eye(len(ix)) - m @ v, r[ix] - m @ beta)
        pred[ix] = z[ix] @ minus
    return pred


def signals(d, ref, w, fit):
    x, good, u = matrix(d)
    idx = [ix[good[ix]] for ix in d.groupby("person").indices.values()]
    clean, raw = residual(x, u, good, idx, w, fit)
    pred = []
    for l, z in enumerate(np.split(clean, 3, axis=1)):
        z = z.reshape(len(d), -1)
        name = "area" + str(l)
        value = (
            crossfit(z, idx, d.y.to_numpy() - ref, name, w)
            if fit
            else z @ w[name + "beta"]
        )
        pred.append(0.25 * value.clip(-0.25, 0.25))
    return np.stack(pred), good


def assess(d, b, w, fit=False):
    ref = parent.scores(d, b, w)[0]["main"]
    idle = parent.roll(d, b, w, 20)["main"][0] == 0
    ranked = ref + branch.design(d, ref, w, fit)[0] * idle
    ensemble, valid = signals(d, ref, w, fit)
    inc = np.median(ensemble, 0)
    delta = {"main": ensemble[1] * idle}
    f, i, k, old, h = a.states(d, ref, w["p388"])
    base = f[:, -2]
    if fit:
        y = d.y.to_numpy()
        obs = y[i] - a.evaluate_policy(d, i, k, old, h)
        soft = ref[i] - a.evaluate_policy(d.assign(y=ref), i, k, old, h)
        target = np.c_[obs, soft] - f[:, [-3]]
        w["trainrisk"] = ranked + delta["main"]
        w["valid_count"] = np.array(valid.sum())
    X = np.c_[
        ensemble[:, i].T,
        inc[i],
        valid[i],
        ref[i],
        d.history.values[i],
        d.last_err.values[i],
        k / h[i],
        h[i] / 42,
        f[:, -3],
    ]
    if fit:
        w["area_mu"] = X.mean(0)
        w["area_sd"] = X.std(0).clip(1e-7)
    z = ((X - w["area_mu"]) / w["area_sd"]).clip(-3, 3)
    if fit:
        co = a.learn(z, target, 439)
        for l, c in enumerate(co):
            w["area_v" + str(l)] = c
    hard, soft = a.predict(z, [w["area_v" + str(l)] for l in range(6)]).T
    future = (0.05 * hard + 0.10 * soft).clip(-0.025, 0.025)
    if fit:
        order = np.zeros((len(d), a.K + 1))
        for ix in d.groupby("person").indices.values():
            for t, j in enumerate(ix[:-1]):
                values = np.sort(ref[ix[t + 1 :]])[::-1][: a.K]
                order[j, 1 : len(values) + 1] = values
        assert (k < h[i]).all() and (order[i, k] > 0).all()
        co = a.learn(z, order[i, k] - f[:, -3], 448)
        for l, c in enumerate(co):
            w["order_v" + str(l)] = c
    competitor = a.predict(z, [w["order_v" + str(l)] for l in range(6)]).ravel()
    free = np.where(valid[i], base + inc[i] - future, base)
    agree = np.where(old, (ensemble[:, i] < 0).all(0), (ensemble[:, i] > 0).all(0))
    robust = np.where(agree, free, base)
    risk = ranked + delta["main"]
    paths = {}
    advance = np.where(old, base, robust)
    alternate = np.where((~old) & valid[i] & agree, base + inc[i] - competitor, base)
    joint = np.minimum(advance, alternate)
    for name, v in [("main", joint), ("order", alternate), ("prior", advance)]:
        Q = np.full((len(d), a.K + 1), np.nan)
        Q[i, k] = v
        paths[name] = (Q, risk)
    return ref, paths


def route(d, paths, w, budget):
    result = {}
    trace = np.zeros((len(d), 7))
    for key, (Q, risk) in paths.items():
        out = np.zeros(len(d))
        for ix in d.groupby("person").indices.values():
            k = round(len(ix) * budget / 100)
            for step, j in enumerate(ix):
                h = len(ix) - step
                if k in (0, h):
                    take = k == h
                    adv = 0.0
                else:
                    adv = Q[j, k]
                    assert np.isfinite(adv)
                    take = adv >= 0
                if key == "main":
                    price = w["p388"][h - 1, k - 1] if 0 < k < h else 0.0
                    trace[j] = [
                        k,
                        h,
                        take,
                        (0 < k < h and take != (risk[j] >= price)),
                        risk[j],
                        price,
                        adv,
                    ]
                out[j] = take
                k -= int(take)
            assert k == 0
        result[key] = out
    return result, trace


def scores(d, b, w, fit=False):
    ref, paths = assess(d, b, w, fit)
    actions, state = route(d, paths, w, 20)
    out = dict(parent=ref, base=b)
    for name, act in actions.items():
        limits = parent.bounds(d, act)
        anchor = b + paths[name][1] - ref
        if fit:
            p = w["p388"]
            for it in range(60):
                candidate = parent.project(anchor, act, limits, p, w["tau"])
                newer = a.price_table(candidate)
                if abs(newer - p).max() < 1e-9:
                    break
                p = newer
            else:
                raise ValueError("projection did not converge")
            w["cost401_" + name] = p
        out[name] = parent.project(anchor, act, limits, w["cost401_" + name], w["tau"])
    return out, state, paths
