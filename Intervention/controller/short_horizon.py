"""Condition value changes on strictly past comparisons of auxiliary forecast error."""

from .state_store import load
from protocol import CACHE
from functools import lru_cache
import numpy as np
from protocol import DEV

from model.common import source

prior = load("neural_quota")
parent = prior.parent
a = parent.a


@lru_cache(None)
def trials(p):
    assert p in DEV
    go, bad, rt = source(p)
    with np.load(CACHE / f"{p}.npz") as f:
        axes = f["axes"].astype(float)
    x = prior.scalp(p)
    spectra = []
    for c in [[13, 14, 15, 16, 17], [7, 31, 22], [4, 30, 25]]:
        v = x[:, c].mean(1).astype(float)
        for lo in [5, 111]:
            f = v[:, lo : lo + 96]
            spec = np.abs(
                np.fft.rfft((f - f.mean(1, keepdims=True)) * np.hanning(96), n=256)
            )
            spectra.extend(
                [
                    np.log(spec[:, l:r].mean(1).clip(0.01)).clip(-3, 9)
                    for l, r in [(4, 8), (8, 13), (13, 26)]
                ]
            )
    eeg = np.c_[axes, np.stack(spectra, 1)]
    ok = go & ~bad & np.isfinite(rt)
    logrt = np.log(np.where(ok, rt, 0.45))

    def ema(x, alpha, init):
        prev = init
        out = []
        for v in x:
            prev = (1.0 - alpha) * prev + alpha * v
            out.append(prev)
        return np.array(out)

    loc = ema(logrt, 0.08, np.log(0.45))
    dev = (logrt - loc).clip(-1, 1)
    miss = (bad & go).astype(float)
    b = np.c_[
        go,
        bad,
        dev,
        abs(dev),
        loc,
        ema(dev, 0.4, 0.0),
        ema(abs(dev), 0.25, 0.0),
        ema(miss, 0.2, 0.0),
    ]
    delta = eeg - ema(eeg, 0.1, eeg[0])
    return np.c_[b, delta], go, ok, rt, loc


TASKS = ["fast", "slow", "miss"]


@lru_cache(None)
def auxiliary_targets(p):
    x, go, ok, rt, loc = trials(p)
    # No cross-block pairs. Label availability is used only during fitting or scoring.
    j = []
    y = []
    for t in range(len(go)):
        h = np.arange(t + 1, min(t + 4, 9 * (t // 9 + 1)))
        h = h[go[h]]
        if not len(h):
            continue
        past = rt[max(0, t - 53) : t + 1][ok[max(0, t - 53) : t + 1]]
        v = [np.nan, np.nan, np.average(~ok[h], weights=0.7 ** (h - t - 1))]
        h = h[ok[h]]
        if len(h) and len(past) >= 8:
            lo, hi = np.quantile(past, [0.2, 0.8])
            v[:2] = [
                np.average(rt[h] < lo, weights=0.7 ** (h - t - 1)),
                np.average(rt[h] > hi, weights=0.7 ** (h - t - 1)),
            ]
        y.append(v)
        j.append(t)
    return np.array(j), np.array(y)


@lru_cache(None)
def completed(p, j):
    _, go, ok, rt, _ = trials(p)
    ind = []
    obs = []
    for t in range(j - 9, j - 1):
        h = np.arange(t + 1, min(t + 4, j))
        h = h[go[h]]
        if not len(h):
            continue
        assert h[-1] < j
        past = rt[max(0, t - 53) : t + 1][ok[max(0, t - 53) : t + 1]]
        v = [np.nan, np.nan, np.average(~ok[h], weights=0.7 ** (h - t - 1))]
        h = h[ok[h]]
        if len(h) and len(past) >= 8:
            lo, hi = np.quantile(past, [0.2, 0.8])
            v[:2] = [
                np.average(rt[h] < lo, weights=0.7 ** (h - t - 1)),
                np.average(rt[h] > hi, weights=0.7 ** (h - t - 1)),
            ]
        ind.append(t)
        obs.append(v)
    return np.array(ind), np.array(obs)


def auxiliary(d, w, name, fit):
    persons = d.person.unique()
    width = 8 if name == "behavior" else trials(persons[0])[0].shape[1]

    def features(p):
        return trials(p)[0][:, :width]

    if fit:
        # Leave one full training person out of each auxiliary fit, including scaling.
        blocks = []
        for p in persons:
            j, y = auxiliary_targets(p)
            X = np.c_[np.ones(len(j)), features(p)[j]]
            temp = []
            for u in y.T:
                m = np.isfinite(u)
                temp.append(np.c_[X[m].T @ X[m], X[m].T @ u[m]])
            blocks.append(temp)
        stats = np.array(blocks)
        total = stats.sum(0)

        def solve(mat):
            base = []
            extra = []
            for gram in mat:
                G = gram[:, :-1]
                rhs = gram[:, -1]
                m = 9
                B = G[:m, :m] + np.diag([0] + [1e-6] * (m - 1))
                bp = np.linalg.solve(B, rhs[:m])
                bz = np.linalg.solve(B, G[:m, m:])
                S = G[m:, m:] - G[m:, :m] @ bz
                v = np.linalg.solve(
                    S + np.diag(np.diag(S).clip(1.0e-6)), rhs[m:] - G[m:, :m] @ bp
                )
                base.append(np.r_[bp, np.zeros(len(v))])
                extra.append(np.r_[-bz @ v, v])
            return np.column_stack(base + extra)

        w[name + "_aux"] = solve(total)
    rows = []
    predictions = []
    for l, (p, ix) in enumerate(d.groupby("person", sort=False).indices.items()):
        co = solve(total - stats[l]) if fit else w[name + "_aux"]
        X = features(p)
        val = co[0] + X @ co[1:]
        behavior, val = np.split(val, 2, axis=1)
        if not fit:
            w["behavior_pred"] = behavior.clip(0, 1)
            w["main_pred"] = (behavior + val).clip(0, 1)
        for j in d.idx.values[ix]:
            ti, y = completed(p, j)
            e0 = (behavior[ti].clip(0, 1) - y) ** 2
            e1 = ((behavior[ti] + val[ti]).clip(0, 1) - y) ** 2
            predictions.append(float(np.nanmean(e0 - e1)))
            u = val[j - 9 : j]
            rows.append(np.r_[u.mean(0), u[-1], u[-3:].mean(0) - u[:3].mean(0)])
    w["past_train" if fit else "past_eval"] = np.array(predictions)
    assert np.all(np.diff(d.person.values) >= 0)

    return np.stack(rows)


def correction(d, ref, w, fit, name):
    if name == "noaux":
        x = np.c_[
            d.go_dev,
            d.go_diff,
            d.go_var,
            d.last_err,
            d.miss,
            d.level,
            d.variation,
            d.slope,
        ]
    else:
        x = auxiliary(d, w, name, fit)
    if fit:
        w[name + "_mu"] = x.mean(0)
        w[name + "_sd"] = x.std(0).clip(1e-7)
    z = ((x - w[name + "_mu"]) / w[name + "_sd"]).clip(-3, 3)
    idx = list(d.groupby("person").indices.values())
    if fit:
        delta = prior.crossfit(z, idx, d.y.to_numpy() - ref, name, w)
    else:
        delta = z @ w[name + "beta"]
    return z, 0.25 * delta.clip(-0.2, 0.2)


def assess(d, b, w, fit=False):
    ref = w["anchor_train"] if fit else w["anchor_eval"]
    f, i, k, old, h = a.states(d, ref, w["price448"])
    base = f[:, -2]
    if fit:
        y = d.y.to_numpy()
        hard = y[i] - a.evaluate_policy(d, i, k, old, h)
        soft = ref[i] - a.evaluate_policy(d.assign(y=ref), i, k, old, h)
        target = np.c_[hard, soft] - f[:, [-3]]
    paths = {}
    for name in ["main"]:
        z, inc = correction(d, ref, w, fit, name)
        X = np.c_[z[i], ref[i], d.history.values[i], k / h[i], h[i] / 42, f[:, -3]]
        if fit:
            w[name + "_vm"] = X.mean(0)
            w[name + "_vs"] = X.std(0).clip(1e-7)
        u = ((X - w[name + "_vm"]) / w[name + "_vs"]).clip(-3, 3)
        if fit:
            co = a.learn(u, target, 449)
            for l, c in enumerate(co):
                w[name + "_net" + str(l)] = c
        observed, predicted = a.predict(
            u, [w[name + "_net" + str(l)] for l in range(6)]
        ).T
        cost = (0.05 * observed + 0.10 * predicted).clip(-0.02, 0.02)
        advantage = base + inc[i] - cost
        Q = np.full((len(d), a.K + 1), np.nan)
        joint = ((base + inc[i] >= 0) != old) & ((base - cost >= 0) != old)
        gain = w["past_train" if fit else "past_eval"]
        Q[i, k] = np.where(joint & (gain[i] > 0), advantage, base)
        risk = ref + inc
        paths[name] = (Q, risk)
        rank = Q.copy()
        value = Q.copy()
        rank[i, k] = base
        value[i, k] = np.where(joint, advantage, base)
        paths["rank"] = (rank, risk)
        paths["free"] = (value, risk)
        if fit and name == "main":
            w["trainrisk"] = risk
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
                    price = w["price448"][h - 1, k - 1] if 0 < k < h else 0.0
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
    out = dict(parent=w["old_train"] if fit else w["old_eval"], base=b, anchor=ref)
    for name, act in actions.items():
        bounds = parent.bounds(d, act)
        risk = paths[name][1]
        if fit:
            p = w["price448"]
            for _ in range(60):
                rank = parent.project(risk, act, bounds, p, 0.0)
                update = a.price_table(rank)
                if abs(update - p).max() < 1e-9:
                    break
                p = update
            else:
                raise ValueError("projection did not converge")
            w[name + "_price"] = p
        out[name] = parent.project(risk, act, bounds, w[name + "_price"], 0.0)
    return out, state, paths


def replay(d, w, budget):
    paths = {
        k[5:]: (v, w["risk_" + k[5:]]) for k, v in w.items() if k.startswith("path_")
    }
    return route(d, paths, w, budget)[0]
