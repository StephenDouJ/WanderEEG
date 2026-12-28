"""Frozen premotor component. Operates on completed trials."""

import numpy as np
import pandas as pd
from protocol import CACHE, DATA
from .common import weights
from . import distance as parent


def motor_history(p):
    with np.load(CACHE / "motor" / f"{p}.npz") as z:
        a = z["erp"].astype(float)
        time = z["t"] / 512.0
    d = pd.read_csv(DATA / f"beh_{p}_sart.csv")
    rt = d["resp.rt"].values
    good = (d.trigger.values == 44) & (d["resp.corr"].values == 1) & np.isfinite(rt)
    logdiff = np.full(len(d), np.nan)
    interval = np.full(len(d), np.nan)
    for i in np.flatnonzero(good):
        if i % 9 and good[i - 1]:
            interval[i] = (time[i] + rt[i]) - (time[i - 1] + rt[i - 1])
        if np.ptp(a[i, -1]) > 100 or np.ptp(a[i, :6], axis=1).max() > 150:
            continue
        hi = int(np.floor(102.5 + 256 * rt[i]))
        if not 102 <= hi <= 360:
            continue
        out = []
        for signal in a[i, :2, hi - 102 : hi]:
            spec = np.fft.rfft((signal - signal.mean()) * np.hanning(102), 256)
            out.append(np.log(max(1e-9, (abs(spec[15:26]) ** 2).sum())))
        logdiff[i] = out[0] - out[1]
    return logdiff, np.c_[rt, interval]


def local(x, r, j):
    ii = np.where(np.isfinite(x[: j - 9]))[0]
    jj = np.where(np.isfinite(x[j - 9 : j]))[0] + j - 9
    if len(ii) < 16 or len(jj) < 4:
        return None

    def standardized(a, b):
        mid = np.median(a)
        return (b - mid) / max(0.07413, np.median(abs(a - mid)) * 1.4826)

    a = x[ii]
    b = x[jj]
    shift = min(3.0, abs(standardized(a, np.median(b))))
    ref = r[ii]
    obs = r[jj]
    mean = np.nanmedian(ref, axis=0)
    sd = np.maximum(0.01, np.nanstd(ref, axis=0))
    u = np.nan_to_num((ref - mean) / sd).clip(-3, 3)
    v = np.nan_to_num((obs - mean) / sd).clip(-3, 3)
    beta = np.linalg.solve(u.T @ u + np.eye(2) * 0.5 * len(a), u.T @ (a - a.mean()))
    z = standardized(u @ beta, v @ beta).clip(-3, 3)
    off = abs(np.median(z))
    return shift, [
        max(0.5 - off, 0),
        max(off - 0.5, 0),
        abs(z[-2:].mean()) - off,
        abs(np.sign(z).mean()),
    ]


def replay(d, p, w):
    prev = weights(p, "distance")
    b = parent.replay(d, p, prev)
    ref = prev["ref"]
    x, r = motor_history(p)
    n = len(d)
    left = round(n * 0.2)
    grid = np.zeros((n + 1, left + 1))
    for h in range(1, n + 1):
        grid[h, 1:] = np.maximum(ref[:, None] + grid[h - 1, :-1], grid[h - 1, 1:]).mean(0)
    scores = []
    marks = []
    last = None
    used = False

    def mapscore(value, key):
        a, c = w[key]
        return np.clip(value + np.interp(value, a, c), 0.001, 0.999)

    mu, sd, beta, lo, hi = w["coef_motor"][0]
    for i, row in enumerate(d.itertuples()):
        h = n - i
        free = 0 < left < h
        price = grid[h - 1, left] - grid[h - 1, left - 1] if free else 0
        gap = b[i] - price
        cur = b[i]
        use = False
        restart = last is not None and row.idx != last + 9
        last = row.idx
        item = local(x, r, row.idx)
        if item is not None and (not free or abs(gap) > 0.01):
            shift, features = item
            if lo * hi > 0:
                cur += np.clip(0.25 * beta * np.clip((shift - mu) / sd, -3, 3), -0.02, 0.02)
            cur = mapscore(np.clip(cur, 0.001, 0.999), "align_motor_0")
            direction = -1 if gap >= 0 else 1
            if free and abs(gap) <= 0.05 and restart and not used and direction * (cur - b[i]) > 0:
                obs = np.array(features + [gap, row.history, left / h])
                margins = []
                for model in w["value_premotor"]:
                    z = np.clip((obs - model[:7]) / model[7:14], -3, 3)
                    margins.append(direction * (z @ model[14:21] + model[-1]))
                if min(margins) > 0:
                    used = use = True
                    cur = price + 0.01 * direction
        scores.append(mapscore(np.clip(cur, 0.001, 0.999), "map_premotor_0"))
        marks.append(use)
        if h == left or (free and gap >= 0):
            left -= 1
    assert left == 0
    return np.array(scores)
