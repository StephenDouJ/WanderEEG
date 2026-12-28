"""Polarity-aligned forward and reverse quadratic dynamics in SART."""

from itertools import combinations

import numpy as np
from scipy.special import expit


def sessions(l):
    m = l[:, 2] == 0
    for u, v in np.unique(l[m, :2], axis=0):
        yield np.flatnonzero(m & (l[:, 0] == u) & (l[:, 1] == v))


def dynamics(u):
    z = (u - u.mean(-1, keepdims=True)) / np.maximum(u.std(-1, keepdims=True), 1.0e-12)
    a, b, c = z[..., :-8], z[..., 4:-4], z[..., 8:]
    H = np.stack([a, b, a * a, b * b, a * b], axis=-1)
    H -= H.mean(-2, keepdims=True)
    H /= np.maximum(H.std(-2, keepdims=True), 1.0e-12)
    A = H.swapaxes(-1, -2)
    W = np.linalg.solve(A @ H + np.eye(5), A @ c[..., None])
    return W[..., 0]


def sign(x):
    return np.where(x < 0, -1.0, 1.0)


def baseline_contrast(x, t=0):
    return x[..., 192 + t : 217 + t].mean(-1) - x[..., 171 + t : 192 + t].mean(-1)


def representation(eeg, l):
    ids = np.flatnonzero(l[:, 2] == 0)
    D = baseline_contrast(eeg.astype(float), -128)
    x = np.zeros((len(l), 96))
    for start in range(0, len(ids), 40):
        pos = ids[start : start + 40]
        wave = eeg[pos].astype(float)
        coeff = (dynamics(wave)[..., 2:] - dynamics(wave[..., ::-1])[..., 2:]) / 2
        x[pos] = coeff.reshape(len(pos), 96)
    original = np.zeros_like(x)
    for i in sessions(l):
        v = x[i]
        x[i] = (v - v.mean(0)) / np.maximum(v.std(0), 1.0e-10) / np.sqrt(96)
        d = D[i]
        original[i] = x[i] * np.repeat(sign(d.mean(0)), 3)
    return original


def smooth(p):
    # Each row uses only the local unlabeled EEG background at prediction.
    width = max(float(np.std(p)) * len(p) ** (-0.2), 1.0e-6)
    K = np.exp(-0.5 * ((p[:, None] - p[None, :]) / width) ** 2)
    return K / K.sum(1, keepdims=True)


def choose(base, z):
    return np.where(expit(base) > 0.5, z[:, 1], z[:, 0])


def contrast(base, z, meta):
    q = expit(base)
    side = q > 0.5
    raw = choose(base, z)
    out = np.zeros_like(base)
    for u, v in np.unique(meta[:, :2], axis=0):
        g = (meta[:, 0] == u) & (meta[:, 1] == v)
        for s in (0, 1):
            ids = np.flatnonzero(g & (side == s))
            if len(ids) < 2:
                continue
            K = smooth(q[ids])
            out[ids] = raw[ids] - K @ raw[ids]
    return out


def direction(base, z, meta):
    c = contrast(base, z, meta)
    return np.where(expit(base) > 0.5, np.minimum(0.0, c), np.maximum(0.0, c))


def subsets(base, meta):
    # The input always contains SART alone. Grouping depends on no report fields.
    assert (meta[:, 2] == 0).all()
    groups = np.column_stack((meta[:, :2], expit(base) > 0.5))
    for group in np.unique(groups, axis=0):
        yield np.flatnonzero((groups == group).all(1))


def local_interaction(base, r, m, meta):
    x = np.zeros_like(r)
    for ids in subsets(base, meta):
        rm = r[ids] * m[ids]
        den = np.linalg.norm(r[ids])
        size = np.linalg.norm(rm)
        if den > 0 and size > 0:
            x[ids] = rm / (size / den)
            np.testing.assert_allclose(np.linalg.norm(x[ids]), den, atol=1.0e-13, rtol=1.0e-12)
    return x


def apply(base, a, beta, meta):
    z = a.mean(0) if a.ndim == 3 else a
    r = direction(base, z, meta)
    m = abs(base)
    side = (expit(base) > 0.5).astype(int)
    x = local_interaction(base, r, m, meta)
    b = np.asarray(beta)
    step = r * b[side] + x * b[side + 2]
    return step


def refine(logits, eeg, design, temporal, dynamics_weights):
    """Keep separate pooled estimates for the raw and normalized basis."""
    X = representation(eeg, design)
    norm = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12) / np.sqrt(3.0)

    def key(s):
        return "".join(map(str, s))

    feature_delta = np.zeros_like(logits)
    additional = np.zeros_like(logits)
    for s in combinations(range(5), 3):
        mask = (design[:, 2] == 0) & ~np.isin(design[:, 9], s)
        estimates = [X[mask] @ temporal["w0_" + key(q)] for q in combinations(s, 2)]
        feature_delta[mask] += float(temporal["b0_" + key(s)]) * np.mean(estimates, 0) / 4
    base = logits + feature_delta
    for s in combinations(range(5), 3):
        mask = (design[:, 2] == 0) & ~np.isin(design[:, 9], s)
        routes = [tuple(i for i in s if i != j) for j in s]
        estimates = np.stack([norm[mask] @ dynamics_weights["w0_" + key(q)] for q in routes])
        additional[mask] += (
            apply(base[mask], estimates, dynamics_weights["b0_" + key(s)], design[mask, :3]) / 4
        )
    return base + additional
