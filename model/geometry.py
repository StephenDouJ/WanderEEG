"""Within-recording covariance and phase statistics."""

import numpy as np


def covariance(x):
    a = x - x.mean(-1, keepdims=True)
    return a @ a.swapaxes(1, 2) / x.shape[-1]


def scale(c, each=False):
    diag = c.diagonal(axis1=1, axis2=2)
    s = np.sqrt(diag if each else diag.mean(0, keepdims=True))
    z = np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)
    return c * z[:, :, None] * z[:, None, :]


def gram(a, b):
    m = a @ b
    return (m + m.swapaxes(-2, -1)) * 0.5, a * b


def norm(x, e):
    d = x.diagonal(axis1=-1, axis2=-2)
    return ((d.sum(-1) ** 2).sum() - 2 * np.vdot(d, d) + np.vdot(e, e) - np.vdot(x, x)) / 4.0


def statistic(r):
    n, c, _ = r.shape
    if n < 4 or c < 4:
        return np.zeros(4)
    m = r.copy()
    u = np.arange(c)
    m[:, u, u] = 0
    total = m.sum(0)
    b = total / n
    v, w = gram(b, b)
    plug = norm(v, w)
    diag = v.diagonal()
    den = (diag.sum() ** 2 - 4 * (diag @ diag) + 2 * np.vdot(w, w)) / 4
    if den <= 0:
        return np.zeros(4)
    rows, entries = gram(m, total - m)
    f = norm(rows.sum(0), entries.sum(0)) - 4 * norm(rows, entries)
    i, j = np.triu_indices(n, 1)
    for left in range(0, len(i), 128):
        sl = slice(left, left + 128)
        f += 4 * norm(*gram(m[i[sl]], m[j[sl]]))
    f /= n * (n - 1) * (n - 2) * (n - 3)
    groups = c * (c - 1) * (c - 2) * (c - 3) // 24
    return np.array([f / den, plug / den, f / (3 * groups), den / (6 * groups)])


def feature(x, names):
    y = x[:, [names.index(c) for c in ("P3", "Pz", "P4")], 103:199].astype(float)
    z = np.fft.rfft((y - y.mean(-1, keepdims=True)) * np.hanning(96), axis=-1)[..., 4]
    return np.divide(z, abs(z), out=np.zeros_like(z), where=abs(z) > 0)


def concentration(u):
    n = len(u)
    return ((abs(u.sum(0)) ** 2 - (abs(u) ** 2).sum(0)) / (n * (n - 1))).mean()
