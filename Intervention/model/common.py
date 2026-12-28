"""Utilities shared by the locked subject-disjoint scoring stack."""

from functools import lru_cache
from pathlib import Path
import os
import numpy as np
import pandas as pd
from protocol import DATA, CACHE, DEV

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints"


@lru_cache(maxsize=1)
def bundle(p):
    if p not in DEV:
        raise ValueError("No development fold for this participant")
    with np.load(WEIGHTS / f"fold_{p}.npz", allow_pickle=False) as z:
        return dict(z)


def weights(p, name):
    return {k.split("/", 1)[1]: a for k, a in bundle(p).items() if k.startswith(name + "/")}


def auxiliary(p, idx):
    fold = bundle(p)
    np.testing.assert_array_equal(fold["aux/idx"], np.asarray(idx))
    if os.environ.get("WANDEREEG_RETRAINED_AUX") == "1":
        with np.load(CACHE / "runs" / "558" / "Medformer" / f"{p}.npz") as z:
            np.testing.assert_array_equal(z["idx"], np.asarray(idx))
            return z["score"]
    return fold["aux/score"]


def allocate(ref, s, budget, kind):
    n = len(s)
    k = int(round(n * budget / 100))
    if kind == "random":
        return np.full(n, k / n)
    if kind == "periodic":
        return np.diff(np.floor(np.arange(n + 1) * k / n + 0.5))
    if kind == "fixed":
        threshold = np.quantile(ref, 1 - budget / 100)
    else:
        # Finite horizon opportunity cost with an empirical IID score distribution.
        assert kind == "dp"
        v = np.zeros((n + 1, k + 1))
        for h in range(1, n + 1):
            take = ref[:, None] + v[h - 1, :k]
            wait = v[h - 1, 1:]
            v[h, 1:] = np.maximum(take, wait).mean(0)
    act = np.zeros(n)
    left = k
    for t, current in enumerate(s):
        h = n - t
        if not left:
            break
        if kind == "dp":
            threshold = v[h - 1, left] - v[h - 1, left - 1]
        if h == left or current >= threshold:
            act[t] = 1
            left -= 1
    assert act.sum() == k
    return act


def Bellman(ref, n):
    k = round(0.2 * n)
    v = np.zeros((n + 1, k + 1))
    for h in range(1, n + 1):
        v[h, 1:] = np.maximum(ref[:, None] + v[h - 1, :k], v[h - 1, 1:]).mean(0)
    return v


@lru_cache(None)
def history(p):
    ng = pd.read_csv(DATA / f"beh_{p}_sart.csv", usecols=["trigger"]).trigger.values == 33
    with np.load(CACHE / f"{p}.npz") as z:
        return ng, z["axes"]


def prior_run(p, j):
    ng, _ = history(p)
    return 8 - np.flatnonzero(ng[j - 9 : j])[0]


def runs(x):
    return np.array([prior_run(p, j) for p, j in zip(x.person, x.idx)])


@lru_cache(None)
def source(p):
    df = pd.read_csv(DATA / f"beh_{p}_sart.csv", usecols=["trigger", "resp.corr", "resp.rt"])
    return df.trigger.values == 44, df["resp.corr"].values == 0, df["resp.rt"].values


@lru_cache(None)
def signal(p):
    assert p in DEV
    go, bad, rt = source(p)
    with np.load(CACHE / "motor" / f"{p}.npz") as z:
        x = z["erp"].astype(float)
        time = z["t"] / 512.0
    n = len(go)
    assert x.shape == (n, 8, 360)
    valid = go & ~bad & np.isfinite(rt) & (np.ptp(x[:, -1], axis=1) <= 100)
    valid &= np.ptp(x[:, :6], axis=2).max(1) <= 150
    return valid, rt, x, time


@lru_cache(None)
def bands(p):
    valid, rt, x, time = signal(p)
    center = np.floor(102.5 + 256 * np.nan_to_num(rt)).astype(int)
    good = valid & (center >= 102) & (center <= 360)
    idx = np.flatnonzero(good)
    act = np.array([x[i, :6, center[i] - 102 : center[i]] for i in idx])
    stim = x[idx, :6, :102]

    def power(u):
        a = (u - u.mean(2, keepdims=True)) * np.hanning(102)
        spec = np.abs(np.fft.rfft(a, 256)) ** 2
        return np.log(spec[:, :, 15:26].sum(2).clip(1e-9))

    pa = power(act)
    ps = power(stim)
    out = np.full((len(valid), 3), np.nan)
    out[idx] = np.c_[pa[:, 0] - pa[:, 1], ps[:, 0] - ps[:, 1], pa[:, :2].mean(1)]
    return out


@lru_cache(None)
def offset(p, j):
    x = bands(p)
    u = x[j - 9 : j]
    u = u[np.isfinite(u[:, 0])]
    past = x[: j - 9]
    past = past[np.isfinite(past[:, 0])]
    if len(u) < 4 or len(past) < 16:
        return np.zeros(4), False
    mu = np.median(past, axis=0)
    sd = 1.4826 * np.median(abs(past - mu), axis=0).clip(0.05)
    diff = ((np.median(u, axis=0) - mu) / sd).clip(-3, 3)
    return np.r_[abs(diff[0]), diff[0], abs(diff[1:])], True


def lower(x, params):
    k = len(x)
    return min(
        ((x - row[:k]) / row[k : 2 * k]).clip(-3, 3) @ row[2 * k : 3 * k] + row[-1]
        for row in params
    )
