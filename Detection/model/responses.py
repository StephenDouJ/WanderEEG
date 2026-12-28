"""Spatial, phase, distribution and reliability features."""

from itertools import combinations

import numpy as np
from scipy.special import expit, logit


def state_features(data):
    def z(v):
        return (v - v.mean(0)) / np.maximum(v.std(0), 1.0e-12)

    power = z(data[:, :, 0])
    shape = expit(z(data[:, :, 1]))
    return np.column_stack([power, z(shape * power)])


def edge_time(eeg):
    x = eeg[:, [14, 15, 16, 11, 12, 18], 103:359].astype(float) - eeg[
        :, [7, 31, 22, 3, 30, 26], 103:359
    ].astype(float)

    def power(t):
        y = x[:, :, t : t + 128]
        return (
            abs(np.fft.rfft((y - y.mean(2, keepdims=True)) * np.hanning(128), n=256, axis=-1)[:, :, 8:13])
            ** 2
        )

    return np.stack([power(t) for t in (0, 64, 128)], axis=1)


def details(power):
    total = power.sum(-1)
    flat = np.abs(np.cumsum(power / total[..., None] - 0.2, -1)[..., :4]).sum(-1)
    return np.log(total).mean(1), flat.mean(1)


def combine_edges(pwr, flat):
    rows = state_features(np.stack([pwr, flat], 2))
    return rows.reshape(len(rows), 4, 3).mean(2)


def remap(base, step, cells, tag):
    if tag == "plain":
        return step

    def single(x, d):
        z = x + d
        if tag == "moment":
            return (z - z.mean()) * x.std() / max(z.std(), 1e-12) + x.mean() - x
        order = np.argsort(z)
        values = np.sort(x)
        _, g, count = np.unique(z[order], return_inverse=True, return_counts=True)
        output = np.empty_like(z)
        output[order] = (np.bincount(g, values) / count)[g]
        if tag == "half":
            output = (output + z) / 2
        return output - x

    _, groups = np.unique(cells, axis=0, return_inverse=True)
    out = np.zeros_like(step)
    for g in np.unique(groups):
        t = groups == g
        out[t] = single(base[t], step[t])
    return out


def features(eeg, l, tag):
    v = eeg[:, :, 103:295].astype(float).reshape(len(eeg), 32, 48, 4).mean(-1)
    return v - v.mean(2, keepdims=True), band(eeg, l, tag)


def band(eeg, l, tag):
    f = np.arange(8, 13)
    ker = np.hanning(96)[:, None] * np.exp(-2j * np.pi * np.outer(np.arange(96) / 256.0, f))

    def project_segment(start):
        y = eeg[:, :, start : start + 96].astype(float)
        y -= y.mean(-1, keepdims=True)
        return y @ ker

    return np.stack([project_segment(7), project_segment(199)], axis=1)


def phase(X, P, l, tag):
    m = l[:, 2] == 0
    a = P.T @ X
    if tag == "unit":
        a = a / np.maximum(np.abs(a), 1.0e-12)
    i, j = np.triu_indices(3, k=1)
    if tag == "diagonal":
        i = j = np.arange(3)
    if tag == "magnitude":
        a = np.abs(a)
    d = (a[:, :, i] * a[:, :, j].conj()).mean(-1)
    d = d[:, 1] - d[:, 0]
    r = (d.imag if tag == "imaginary" else d.real).copy()
    r[~m] = 0.0
    for u, v in np.unique(l[m, :2], axis=0):
        t = m & (l[:, 0] == u) & (l[:, 1] == v)
        r[t] = (r[t] - r[t].mean(0)) / r[t].std(0).clip(min=1.0e-14)
    return r


def project(x, l, P, template, tag):
    def norm(a):
        a = a - a.mean(-1, keepdims=True)
        return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1.0e-12)

    data = (P.T @ x).reshape(-1, 3, 3, 16)[:, :, :, 3:13]
    data = data - data.mean(-1, keepdims=True)
    temp = norm(template.reshape(3, 3, 16)[:, :, 3:13])
    score = (data * temp).sum(-1)
    if tag != "amplitude":
        score = (norm(data) * temp).sum(-1)
    m = l[:, 2] == 0
    out = np.zeros((len(x), 9))
    for u, v in np.unique(l[m, :2], axis=0):
        t = m & (l[:, 0] == u) & (l[:, 1] == v)
        out[t] = score[t].mean(0).ravel()
    if tag == "displaced":
        temp = norm(np.roll(template, 16, axis=1).reshape(3, 3, 16)[:, :, 3:13])
        score = (norm(data) * temp).sum(-1)
    return out, score.reshape(-1, 9)


def response(pair, l, center, w, tag):
    z, r = pair
    m = l[:, 2] == 0
    bg = ((z - center) @ w[:9]) * m
    if tag == "bg_only":
        return bg
    local = r @ w[9:]
    for u, v in np.unique(l[m, :2], axis=0):
        t = m & (l[:, 0] == u) & (l[:, 1] == v)
        local[t] -= local[t].mean()
    local[~m] = 0.0
    if tag == "local":
        return local
    return bg - local if tag == "reverse" else bg + local


def views(pair, l, center, w, extra):
    return np.column_stack(
        [
            response(pair, l, center, w[:18], "main"),
            response(pair, l, center, w[18:27], "bg_only"),
            extra @ w[27:],
        ]
    )


def project_spatial_response(eeg, design, fit, native):
    inputs, signal = features(eeg, design, "main")
    out = {}
    for q in combinations(range(5), 2):
        k = "".join(map(str, q))
        delta = np.mean(
            [
                views(
                    project(inputs, design, u[:96].reshape(32, 3), u[96:240].reshape(3, 48), "main"),
                    design,
                    u[240:249],
                    u[249:],
                    phase(signal, u[:96].reshape(32, 3), design, "main"),
                )
                for u in fit["main" + k]
            ],
            0,
        )
        out[q] = delta
    return out


def adjust_spatial_response(delta, coef):
    delta = delta.copy()
    delta[:, 0] += np.maximum(delta[:, 2], 0)
    return np.where(
        np.maximum(delta[:, 1], 0) * coef[1] > -np.minimum(delta[:, 0], 0) * coef[0],
        np.maximum(delta[:, 1], 0) * coef[1],
        np.minimum(delta[:, 0], 0) * coef[0],
    )


def project_visit_score(eeg, design, fit, native):
    # Rebuild the two signed visit regressions from EEG and six-person source predictions.
    s = design[:, 2] == 0
    a = eeg[s].astype(float)
    a -= a[:, :, 52:103].mean(-1, keepdims=True)
    edges = 103 + np.rint(12.8 * np.arange(1, 13)).astype(int)
    bands = np.stack([a[:, :, i:j].mean(-1) for i, j in zip(edges, edges[1:])], 1)
    for section in [bands[:, :4], bands[:, 4:]]:
        section /= np.maximum(np.sqrt(np.sum(section**2, axis=(1, 2), keepdims=True)), 1.0e-12)
    diff = bands[:, :4].mean(1) - bands[:, 4:].mean(1)
    inputs = np.zeros((len(design), 11 * 32))
    visits = []
    for u, v in np.unique(design[s, :2], axis=0):
        t = s & (design[:, 0] == u) & (design[:, 1] == v)
        visits.append(t)
        d = diff[t[s]]
        d = d - d.mean(0)
        d = d / np.sqrt(np.mean(d**2))
        inputs[t] = np.concatenate([d] * 4 + [-4 * d / 7] * 7, axis=1)
    out = {}
    for q in combinations(range(5), 2):
        k = "".join(map(str, q))
        scores = inputs @ fit["main" + k].T
        stats = fit["scalemain" + k]
        delta = np.zeros((len(design), 2))
        valid = s & ~np.isin(design[:, 9], q)
        for col, j in enumerate(q):
            prob = np.zeros(len(design))
            prob[design[:, 9] != j] = native[str(j)]
            for t in visits:
                if not np.any(valid & t):
                    continue
                p = prob[t]
                old = np.log(p / (1 - p))
                x = scores[t, col]
                scale = old.std() * x.std()
                corr = np.mean((old - old.mean()) * (x - x.mean())) / max(scale, 1.0e-10)
                delta[t] += 2 * np.sum(
                    (np.array([p.mean(), corr]) - stats[:, col, :]) * stats[:, 2, :], axis=1
                )
        out[q] = delta
    return out


def adjust_visit_score(delta, coef):
    return np.maximum(delta[:, 0], 0) * coef[0] + np.minimum(delta[:, 1], 0) * coef[1]


def project_covariance(eeg, design, fit, native):
    groups = [
        [0, 1, 2, 3],
        [26, 27, 28, 29],
        [4, 5, 6, 7],
        [22, 23, 24, 25],
        [8, 9, 10, 11],
        [18, 19, 20, 21],
        [12, 30, 31],
        [13, 14, 15, 16, 17],
    ]
    m = design[:, 2] == 1
    A = np.zeros((len(eeg), 8))
    B = np.zeros((len(eeg), 28))
    off = np.triu_indices(8, 1)

    def standard(X):
        X = X - X.mean(0)
        return X / max(np.sqrt(np.mean(X**2)), 1e-12)

    for person, v in np.unique(design[m, :2], axis=0):
        sel = m & (design[:, 0] == person) & (design[:, 1] == v)
        signal = eeg[sel, :, 7:199].astype(float)
        q = np.stack([signal[:, g].mean(1) for g in groups], 1)
        covs = []
        for view in np.split(q, 2, axis=-1):
            view = view - view.mean(2, keepdims=True)
            C = view @ view.transpose(0, 2, 1) / 96
            covs.append(0.9 * C + np.eye(8) * (0.1 * np.trace(C, axis1=1, axis2=2) / 8)[:, None, None])
        vals, U = np.linalg.eigh((covs[0] + covs[1]).mean(0) * 0.5)
        R = (U / np.sqrt(vals)) @ U.T
        D = R @ (covs[1] - covs[0]) @ R
        A[sel] = standard(np.diagonal(D, axis1=1, axis2=2))
        B[sel] = standard(D[:, off[0], off[1]] * np.sqrt(2))
    out = {}
    for q in combinations(range(5), 2):
        k = "".join(map(str, q))
        coef = fit["reference1_" + k]
        a = A @ coef[:8]
        b = B @ coef[8:]
        out[q] = (a + np.where(a * b > 0, b, 0.0)) * float(fit["w1_" + k][0])
    return out


def project_response_template(eeg, design, weights, native):
    # Replay using only the allowed metadata, EEG and prior out-of-training-set networks.
    groups = [
        [0, 1, 2, 3],
        [26, 27, 28, 29],
        [4, 5, 6, 7],
        [22, 23, 24, 25],
        [8, 9, 10, 11],
        [18, 19, 20, 21],
        [12, 30, 31],
        [13, 14, 15, 16, 17],
    ]

    def key(q):
        return "".join(map(str, q))

    models = {}
    for k in [1, 2]:
        for q in combinations(range(5), k):
            a = np.zeros(len(design))
            a[~np.isin(design[:, 9], q)] = logit(native[key(q)].astype(float))
            models[q] = a
    x = np.zeros((len(design), 16))
    for uid, v in np.unique(design[:, :2], axis=0):
        m = (design[:, 2] == 0) & (design[:, 0] == uid) & (design[:, 1] == v)
        block = eeg[m, :, 103:199].astype(float)
        out = []
        for g in groups:
            a = block[:, g]
            a = (a - a.mean(2, keepdims=True)).mean(1)
            b = a.sum(0) - a
            s = a * b / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1.0e-28)[:, None]
            out.extend([s.sum(1), s[:, 51:].sum(1)])
        f = np.column_stack(out)
        x[m] = (f - f.mean(0)) / np.maximum(1.0e-12, f.std(0))
    raw = {}
    for i, j in combinations(range(5), 2):
        t = (i, j)
        pos = x @ weights["w0_" + key(t)]
        spread = np.zeros(len(eeg))
        low = np.zeros(len(eeg), bool)
        for uid, v in np.unique(design[:, :2], axis=0):
            m = (
                (design[:, 2] == 0)
                & (design[:, 0] == uid)
                & (design[:, 1] == v)
                & ~np.isin(design[:, 9], t)
            )
            if not m.any():
                continue
            z = np.column_stack([models[q][m] for q in [(i,), (j,), t]])
            u = z - z.mean(0)
            scale = 2 * np.mean(np.maximum(u, 0.0) ** 2, axis=0) / np.maximum(z.std(0), 1.0e-12)
            spread[m] = scale[2] - scale[:2].mean()
            low[m] = (u[:, :2] < 0).all(1)
        raw[t] = spread, pos, low
    routes = {}
    for S in combinations(range(5), 3):
        for j, c in zip(S, weights["cal" + key(S)]):
            a, pos, low = raw[tuple(t for t in S if t != j)]
            d = a - c
            routes[S, j] = np.where(
                (design[:, 2] == 0)
                & ~np.isin(design[:, 9], [t for t in S if t != j])
                & (((pos > 0) & (d > 0)) | ((pos < 0) & (d < 0) & low)),
                d,
                0.0,
            )
    return routes


def project_reliability(eeg, design, weights, native):
    def name(q):
        return "".join(map(str, q))

    def R(r, m):
        return r * m / (1 + (m - 1) * r)

    # Build normalized cross-products directly, independently of training code.
    groups = []
    for u, v in np.unique(design[:, :2], axis=0):
        sel = (design[:, 2] == 0) & (design[:, 0] == u) & (design[:, 1] == v)
        n = int(sel.sum())
        x = eeg[sel, :, 103:199].astype(float)
        x = (x - x.mean(2, keepdims=True)).reshape(n, -1)
        mat = x @ x.T
        energy = mat.trace()
        a = np.clip((mat.sum() - energy) / max((n - 1) * energy, 1.0e-20), 0, 1)
        e = energy - mat.diagonal()
        leave = np.clip(
            (mat.sum() - 2 * mat.sum(1) + mat.diagonal() - e) / np.maximum((n - 2) * e, 1.0e-20), 0, 1
        )
        groups.append((sel, a, leave))
    scores = {}
    for q in combinations(range(5), 2):
        usable = ~np.isin(design[:, 9], q)
        z = np.zeros(len(eeg))
        z[usable] = logit(native[name(q)].astype(float))
        scores[q] = z
    routes = {}
    for S in combinations(range(5), 3):
        for j, c in zip(S, weights["cal" + name(S)]):
            q = tuple(t for t in S if t != j)
            ref, m = weights["w0_" + name(q)]
            val = np.zeros(len(eeg))
            for idx, r, leave in groups:
                if np.isin(design[idx, 9], q).any():
                    continue
                diff = R(ref, m) - R(r, m)
                a = c - scores[q][idx].mean()
                d = a * diff
                if d < 0:
                    sigma = R(leave, m).std() * np.sqrt(len(leave) - 1)
                    d *= max(0.0, 1.0 - sigma / max(abs(diff), 1.0e-12))
                val[idx] = d
            routes[S, j] = val
    return routes


def project_rank_shift(eeg, design, weights, native, prev):
    def name(q):
        return "".join(map(str, q))

    def R(r, m):
        return r * m / (1 + (m - 1) * r)

    # Build normalized cross-products directly, independently of training code.
    from scipy.stats import rankdata

    groups = []
    for u, v in np.unique(design[:, :2], axis=0):
        sel = (design[:, 2] == 0) & (design[:, 0] == u) & (design[:, 1] == v)
        n = int(sel.sum())
        x = eeg[sel, :, 103:199].astype(float)
        x = (x - x.mean(2, keepdims=True)).reshape(n, -1)
        mat = x @ x.T
        energy = mat.trace()
        a = np.clip((mat.sum() - energy) / max((n - 1) * energy, 1.0e-20), 0, 1)
        e = energy - mat.diagonal()
        leave = np.clip(
            (mat.sum() - 2 * mat.sum(1) + mat.diagonal() - e) / np.maximum((n - 2) * e, 1.0e-20), 0, 1
        )
        groups.append((sel, a, leave))
    scores = {}
    for q in combinations(range(5), 2):
        usable = ~np.isin(design[:, 9], q)
        z = np.zeros(len(eeg))
        z[usable] = logit(native[name(q)].astype(float))
        scores[q] = z
    routes = {}
    for S in combinations(range(5), 3):
        for j, c in zip(S, weights["cal" + name(S)]):
            q = tuple(t for t in S if t != j)
            ref, m = weights["w0_" + name(q)][[0, -1]]
            val = np.zeros(len(eeg))
            for idx, r, leave in groups:
                if np.isin(design[idx, 9], q).any():
                    continue
                diff = R(ref, m) - R(r, m)
                a = c - scores[q][idx].mean()
                d = a * diff
                if d < 0:
                    sigma = R(leave, m).std() * np.sqrt(len(leave) - 1)
                    d *= max(0.0, 1.0 - sigma / max(abs(diff), 1.0e-12))
                order = (2 * rankdata(R(leave, m)) - len(leave) - 1) / len(leave)
                val[idx] = -min(d, 0.0) * order * float(prev["b0_" + name(S)])
            routes[S, j] = val
    return routes


def project_rank_conflict(eeg, design, cache, prior):
    from functools import lru_cache

    from scipy.stats import rankdata

    groups = []
    t = design[:, 2] == 0
    for u, v in np.unique(design[t, :2], axis=0):
        groups.append(np.flatnonzero(t & (design[:, 0] == u) & (design[:, 1] == v)))

    @lru_cache(None)
    def rank(s):
        held = ~np.isin(design[:, 9], s)
        a = np.zeros((len(eeg), 32))
        a[held] = cache["held_" + "".join(map(str, s))][:, 1::2]
        z = np.zeros(len(eeg))
        for ids in groups:
            if held[ids[0]]:
                # Match the original row-major reduction before strict sign comparison.
                z[ids] = np.ascontiguousarray((2 * rankdata(a[ids], axis=0) - 1) / len(ids) - 1).mean(1)
        return z

    routes = {}
    for s in combinations(range(5), 3):
        for j in s:
            q = tuple(i for i in s if i != j)
            a, b, c = rank(q[:1]), rank(q[1:]), rank(q)
            g = np.where((a * b > 0) & (a * c < 0), np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)
            z = np.zeros(len(g))
            for ids in groups:
                if design[ids[0], 9] not in q:
                    z[ids] = g[ids] - g[ids].mean()
            routes[s, j] = z * float(prior["b0_" + "".join(map(str, s))])
    return routes
