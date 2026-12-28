"""Nested feature views. Each new channel uses data through the decision time only."""

from functools import lru_cache
import pandas as pd
import numpy as np
from protocol import DATA, CACHE
from model.common import source
import model.common as m


@lru_cache(None)
def waveform(p):
    with np.load(CACHE / "erp" / f"{p}.npz") as z:
        return z["ms"], z["erp"].astype(float), z["t"] / 512


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-10)


@lru_cache(None)
def compact(p, end):
    go, bad, rt = source(p)
    ix = np.flatnonzero(go[end - 9 : end]) + end - 9
    if bad[ix].any():
        return None
    ms, x, t = waveform(p)
    y = x[ix][:, [1, 3]][:, :, (ms >= 200) & (ms < 500)]
    v = y - y.mean(-1, keepdims=True)
    return unit(unit(v).mean(0)), np.log(np.median(v[:, 0].std(-1)).clip(0.01))


def template(v):
    v = np.median(v, axis=0)
    return unit(v - v.mean(-1, keepdims=True))


@lru_cache(None)
def event(p, j):
    go, bad, rt = source(p)
    g = go[j - 18 : j].reshape(2, 9)
    r = np.log(rt[j - 18 : j][g.ravel()]).reshape(2, 8)
    prev = bad[j - 18 : j - 9][~g[0]][0]
    h = [x[0] for k in range(9, j - 17, 9) if (x := compact(p, k)) is not None]
    if len(h) < 4:
        return [np.nan] * 14
    u, a = compact(p, j - 9)
    v, b = compact(p, j)
    ref = template(h)
    rel = (template(h[::2]) * template(h[1::2])).sum(-1).clip(0, 1)
    change = ((v - u) * ref).sum(-1)
    return [
        change[0] * rel[0],
        change[0],
        v[0] @ ref[0],
        (v[0] - u[0]) @ template(h[:4])[0],
        change[1] * rel[1],
        b - a,
        *r.mean(1),
        *r.std(1),
        float(prev),
        *np.argmax(~g, axis=1),
        len(h),
    ]


@lru_cache(None)
def bounds(p, j):
    ms, x, t = waveform(p)
    go = source(p)[0]
    h = [x[0] for k in range(9, j - 17, 9) if (x := compact(p, k)) is not None]
    _, x, _ = waveform(p)
    ref = template(h)[0]
    rel = max(template(h[::2])[0] @ template(h[1::2])[0], 0.0)

    def series(end):
        w = x[end - 9 : end][go[end - 9 : end], 1][:, (ms >= 200) & (ms < 500)]
        u = unit(w - w.mean(-1, keepdims=True))
        return unit(u.sum(0) - u) @ ref, unit(u.sum(0)) @ ref

    a, c = series(j - 9)
    b, d = series(j)
    return rel * np.r_[(b[:, None] - a).ravel(), b - c, d - a]


@lru_cache(None)
def blocks(p):
    return pd.read_csv(DATA / f"beh_{p}_sart.csv", usecols=["blocks.thisN"])["blocks.thisN"].values


@lru_cache(None)
def splitgo(p, j):
    go, bad, rt = source(p)
    v = compact(p, j)
    if v is None:
        return None
    ms, x, t = waveform(p)
    u = x[j - 9 : j][go[j - 9 : j], 1][:, (ms >= 200) & (ms < 500)]
    u = unit(u - u.mean(-1, keepdims=True))
    return np.stack([unit(u[4:].sum(0)) - unit(u[:4].sum(0)), v[0][0]])


@lru_cache(None)
def local(p, j):
    go, bad, r = source(p)
    h = []
    mask = []
    b = blocks(p)
    for k in range(9, j, 9):
        v = splitgo(p, k)
        if v is None:
            continue
        h.append(v)
        mask.append(-1 if k == 9 else int(b[k - 9] != b[k - 10]))
    is_start = np.array(mask) == 1
    other = np.array(mask) == 0
    if min(is_start.sum(), other.sum()) < 2:
        return None
    hh = np.stack(h)
    ref = template(hh[:, 1])
    v = splitgo(p, j)
    change, level = v @ ref
    hist, old = np.median(hh[is_start] @ ref, axis=0)
    ng = ~go[j - 9 : j]
    rt = np.log(r[j - 9 : j][~ng])
    return [
        change - hist,
        change,
        change - np.median(hh[other, 0] @ ref),
        level - old,
        v[0] @ h[-1][1],
        hist,
        rt[0],
        rt.mean(),
        rt.std(),
        np.argmax(ng),
        float(bad[j - 9 : j][ng][0]),
        len(h),
        is_start.sum(),
    ]


@lru_cache(None)
def endpoints(p, j):
    b = blocks(p)
    h = []
    mask = []
    for k in range(9, j, 9):
        v = splitgo(p, k)
        if v is not None:
            h.append(v[1])
            mask.append(k > 9 and b[k - 9] != b[k - 10])
    h = np.stack(h)
    mask = np.array(mask)
    current = splitgo(p, j)[1]
    ref = template(h)
    ms, x, _ = waveform(p)
    go = source(p)[0]
    waves = x[j - 9 : j][go[j - 9 : j], 1][:, (ms >= 200) & (ms < 500)]
    u = unit(waves - waves.mean(-1, keepdims=True))
    shifts = unit(u.sum(0) - u) @ ref - np.median(h[mask] @ ref)
    drop = []
    for k in range(len(h)):
        r = template(np.delete(h, k, axis=0))
        keep = mask.copy()
        keep[k] = False
        drop.append(current @ r - np.median(h[keep] @ r))
    z = np.array(drop)
    return [shifts.min(), shifts.max(), z.min(), z.max(), z[mask].min(), z[mask].max()]


@lru_cache(None)
def context(p):
    go, bad, rt = m.source(p)
    _, _, _, time = m.signal(p)
    ok = go & ~bad & np.isfinite(rt)
    mask = ok & np.roll(ok, 1) & (np.arange(len(rt)) % 9 != 0)
    delay = (time + rt) - np.roll(time + rt, 1)
    assert np.all(delay[mask] > 0)
    return np.c_[rt, np.where(mask, delay, np.nan)]


@lru_cache(None)
def dynamics(p, j):
    x = m.bands(p)[:, 0]
    v = x[j - 9 : j]
    old = x[: j - 9]
    good = np.isfinite(old)
    now = np.isfinite(v)
    if now.sum() < 4 or good.sum() < 16:
        return np.zeros((5, 4)), False
    c = context(p)
    z = c[: j - 9][good]
    cur = c[j - 9 : j][now]
    ref = old[good]
    obs = v[now]
    mu = np.nanmedian(z, axis=0)
    scale = np.nanstd(z, axis=0).clip(0.01)

    def center(a):
        return np.nan_to_num((a - mu) / scale).clip(-3, 3)

    r = center(z)
    q = center(cur)
    responses = []

    def feats(base, val):
        mid = np.median(base)
        adj = ((val - mid) / max(0.07413, 1.4826 * np.median(abs(base - mid)))).clip(-3, 3)
        loc = abs(np.median(adj))
        return np.r_[
            max(0, 0.5 - loc),
            max(0, loc - 0.5),
            abs(adj[-2:].mean()) - loc,
            abs(np.sign(adj).mean()),
        ]

    for cols in [[0, 1], [0], [1]]:
        u = r[:, cols]
        w = q[:, cols]
        beta = np.linalg.solve(
            u.T @ u + 0.5 * len(ref) * np.eye(len(cols)), u.T @ (ref - ref.mean())
        )
        responses.append(feats(ref - u @ beta, obs - w @ beta))
        if len(cols) == 2:
            shared = feats(u @ beta, w @ beta)
    return np.stack(responses + [shared, feats(ref, obs)]), True


def augment(x, d, width):
    by_person = {}
    for p in d.person.unique():
        with np.load(CACHE / f"{p}.npz") as z:
            emb = z["embedding"].astype(float)
        by_person[p] = emb / np.linalg.norm(emb, axis=1)[:, None].clip(1e-10)
    e = np.stack([by_person[p][j - 9 : j] for p, j in zip(d.person, d.idx)])
    x = np.concatenate([x, e.astype(np.float32)], axis=2)
    if width == 534:
        return x
    key = d[["person", "idx"]].values
    ok = (d.person == d.person.shift()) & d.idx.diff().eq(9)
    w = np.zeros((len(d), 4 if width == 538 else 24))
    for i in np.flatnonzero(ok & d.miss.eq(0) & d.miss.shift().eq(0) & d.last_err.eq(0)):
        p, j = key[i]
        a = event(p, j)[0]
        if np.isfinite(a):
            b = bounds(p, j)[:64]
            w[i, :4] = [1, a, b.min(), b.max()]
    if width >= 558:
        for i in np.flatnonzero(~ok & d.miss.eq(0)):
            p, j = key[i]
            hist = local(p, j)
            if hist is not None and np.isfinite(hist).all():
                w[i, 4:] = [1, *hist, *endpoints(p, j)]
    x = np.concatenate([x, np.repeat(w[:, None, :], 9, axis=1).astype(np.float32)], axis=2)
    if width == 568:
        a = np.zeros((len(d), 9, 10), dtype=np.float32)
        for i, (p, j) in enumerate(key):
            lr = m.bands(p)[j - 9 : j, 0]
            gap = context(p)[j - 9 : j, 1]
            a[i, :, 0] = np.isfinite(lr)
            a[i, :, 1] = np.nan_to_num(lr)
            a[i, :, 2] = np.isfinite(gap)
            a[i, :, 3] = np.nan_to_num(gap)
            dev, ok = m.offset(p, j)
            feats, valid = dynamics(p, j)
            assert valid == ok
            a[i, :, 4] = ok
            a[i, :, 5] = dev[0]
            a[i, :, 6:] = feats[3]
        x = np.concatenate([x, a], axis=2)
    assert np.isfinite(x).all() and x.shape == (912, 9, width)
    return x
