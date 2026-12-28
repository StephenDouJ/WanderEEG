"""Frozen boundary component. Operates on completed trials."""

import numpy as np
from protocol import CACHE
from .common import source, signal, offset, lower, weights, Bellman
from . import premotor as parent
from functools import lru_cache


@lru_cache(None)
def trace(p):
    valid, _, x, _ = signal(p)
    u = x[:, :2, :102].copy()
    u -= u.mean(2, keepdims=True)
    power = np.abs(np.fft.rfft(u * np.hanning(102), 256)) ** 2
    alpha = np.log(power[:, :, 8:13].sum(2).clip(1.0e-8)).mean(1)
    ac = np.mean((u[:, :, 8:] * u[:, :, :-8]).mean(2) / (u**2).mean(2).clip(1e-7), 1)
    z = np.c_[alpha, ac]
    z[~valid] = np.nan
    return z


@lru_cache(None)
def pre(p, j):
    z = trace(p)
    hist = z[: j - 9]
    now = z[j - 9 : j]
    if np.isfinite(hist[:, 0]).sum() < 16 or np.isfinite(now[:, 0]).sum() < 4:
        return [0, 0, False]
    return [
        *(
            (np.nanmedian(now, axis=0) - np.nanmedian(hist, axis=0))
            / np.nanstd(hist, axis=0).clip(0.001)
        ).clip(-3, 3),
        True,
    ]


@lru_cache(None)
def matched(p):
    go, bad, rt = source(p)
    with np.load(CACHE / "erp" / f"{p}.npz") as z:
        brain = z["erp"].astype(float)
        ms = z["ms"]
    time = signal(p)[3]
    interval = np.r_[0, np.diff(time)]
    valid = (np.arange(len(go)) % 9 != 0) & np.roll(go & ~bad & np.isfinite(rt), 1) & ~bad
    valid &= (np.ptp(brain[:, 3], axis=1) <= 100) & (np.ptp(brain[:, 1], axis=1) <= 150)
    cond = np.c_[np.roll(rt, 1), interval]
    y = brain[:, 1][:, (ms >= 300) & (ms < 500)].mean(1) - brain[:, 1][
        :, (ms >= -200) & (ms < 0)
    ].mean(1)
    return go, valid, cond, y


@lru_cache(None)
def wave(p, j):
    go, valid, x, y = matched(p)
    now = j - 9 + np.flatnonzero(~go[j - 9 : j])[0]
    h = np.flatnonzero((valid & go)[: j - 9])
    if not valid[now] or len(h) < 8:
        return 0.0, False
    dist = ((x[h] - x[now]) / x[h].std(0).clip(0.015)) ** 2
    near = h[np.argsort(dist.sum(1), kind="stable")[:5]]
    return ((y[now] - np.median(y[near])) / max(y[h].std(), 1.0)).clip(-3, 3), True


def lower(x, params):
    k = len(x)
    return min(
        ((x - row[:k]) / row[k : 2 * k]).clip(-3, 3) @ row[2 * k : 3 * k] + row[-1]
        for row in params
    )


def replay(d, p, w):
    assert "y" not in d and all(d.person == p)
    par = weights(p, "premotor")
    b = parent.replay(d, p, par)

    n = len(d)
    left = round(0.2 * n)
    v = Bellman(par["ref"], n)
    near_used = False
    down_used = False
    triggered = False
    out = []
    marks = []
    last = None
    lastwait = False
    prev = None
    co = w["co_offset"][0]
    for i, row in enumerate(d.itertuples()):
        j = row.idx
        h = n - i
        free = left > 0 and h > left
        price = v[h - 1, left] - v[h - 1, left - 1] if free else 0.0
        gap = b[i] - price if free else 0.0
        wait = gap < 0
        x = b[i]
        if gap < -0.05 and not near_used:
            dev, ok = offset(p, j)
            alpha, acf, ok2 = pre(p, j)
            if ok and ok2:
                obs = np.array([row.go_dev, row.go_var, row.history, gap, dev[0], alpha, acf])
                bank = w["bank_prestim"]
                lib = bank[(bank[:, 7] != p) & ((bank[:, 3] < -0.1) == (gap < -0.1))]
                order = np.argsort(
                    np.sum(((obs - lib[:, :7]) / w["sd_prestim"]) ** 2, axis=1), kind="stable"
                )
                _, first = np.unique(lib[order, 7], return_index=True)
                nn = lib[order[sorted(first)[:7]]]
                if len(nn) == 7 and nn[:, 8].sum() >= 4 and nn[:, 9].sum() > 0:
                    near_used = True
                    x += 0.035
        if gap > 0.05 and not down_used:
            amp, ok = wave(p, j)
            obs = np.array(
                [h / n, left / h, gap, row.history, row.go_dev, row.go_var, row.shift, amp]
            )
            if ok and lower(obs, w["coef_matched_0"]) > 0:
                down_used = True
                x -= 0.035
        vec = np.array([row.go_mean, row.go_var])
        flag = False
        if not triggered and wait and lastwait and j == last + 9:
            change = np.clip((vec - prev) / w["sd_offset"], -3, 3) @ co
            obs = np.array([h / n, left / h, gap, row.history, row.go_var, change])
            state = obs[:3]
            values = [
                np.clip((state - r[:3]) / r[3:6], -3, 3) @ r[6:9] + r[-1]
                for r in w["wait_boundary"]
            ]
            wait_value = max(0.0, np.mean(values))
            if change > 0 and lower(obs, w["gain_offset_0"]) > wait_value:
                x = price + 0.01
                flag = triggered = True
        last = j
        lastwait = wait
        prev = vec
        if h == left or (free and not wait):
            left -= 1
        out.append(x)
        marks.append(flag)
    assert left == 0
    return np.array(out)
