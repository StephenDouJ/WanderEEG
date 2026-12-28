"""SART. Local dynamics, ordinal asymmetry, slow troughs and connectivity."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

regions = [
    "Fp1 AF3 F7 F3 Fz F4 F8 AF4 Fp2",
    "FC1 FC5 C3 Cz C4 FC6 FC2",
    "T7 T8 CP5 CP6",
    "CP1 CP2 P3 Pz P4 P7 P8",
    "PO3 PO4 O1 Oz O2",
]


def dynamics(u):
    z = (u - u.mean(-1, keepdims=True)) / np.maximum(u.std(-1, keepdims=True), 1.0e-12)
    a, b, c = z[..., :-8], z[..., 4:-4], z[..., 8:]
    H = np.stack([a, b, a * a, b * b, a * b], axis=-1)
    H -= H.mean(-2, keepdims=True)
    H /= np.maximum(H.std(-2, keepdims=True), 1.0e-12)
    A = H.swapaxes(-1, -2)
    W = np.linalg.solve(A @ H + np.eye(5), A @ c[..., None])
    return W[..., 0]


def direction(x):
    return (dynamics(x)[..., 2:] - dynamics(x[..., ::-1])[..., 2:]) / 2


def triples(x, lag=4):
    a, b, c = x[..., : -2 * lag], x[..., lag:-lag], x[..., 2 * lag :]
    freq = np.stack(
        [
            ((a < b) & (b < c)).sum(-1),
            ((a < c) & (c < b)).sum(-1),
            ((b < a) & (a < c)).sum(-1),
            ((a > b) & (b > c)).sum(-1),
            ((c < a) & (a < b)).sum(-1),
            ((b < c) & (c < a)).sum(-1),
        ],
        axis=-1,
    )
    n = freq.sum(-1)
    assert np.all(n > 0)
    p, q = np.split(freq / n[..., None], 2, axis=-1)
    return p - q, p + q, n


def norm(x, h, ids):
    v = x.reshape(len(ids), -1)
    out = np.zeros((len(h), v.shape[1]))
    for uv in np.unique(h[ids, :2], axis=0):
        m = np.all(h[ids, :2] == uv, axis=1)
        a = v[m]
        t = (a - a.mean(0)) / np.maximum(a.std(0), 1.0e-10)
        out[ids[m]] = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1.0e-12)
    assert np.isfinite(out).all()
    return out


def local_features(eeg, h, near):
    """Use a fixed spatial average and a leave-one-window-out spatial predictor."""
    ids = np.flatnonzero(h[:, 2] == 0)
    smooth = np.eye(32)[near].mean(1)
    out = [np.zeros((len(h), 96)) for _ in range(2)]
    for u, v in np.unique(h[ids, :2], axis=0):
        ii = ids[(h[ids, 0] == u) & (h[ids, 1] == v)]
        n = len(ii)
        sig = eeg[ii].astype(float)
        d = sig - sig.mean(-1, keepdims=True)
        Q = d @ d.transpose(0, 2, 1)
        Q /= Q.trace(axis1=1, axis2=2)[:, None, None]
        C = (Q.sum(0) - Q) / (n - 1)
        gram = C[:, near[:, :, None], near[:, None, :]]
        rhs = C[:, near, np.arange(32)[:, None]]
        reg = gram.trace(axis1=-1, axis2=-2) / (4 * np.sqrt(n - 1))
        w = np.linalg.solve(gram + reg[..., None, None] * np.eye(4), rhs[..., None])[..., 0]
        recon = np.einsum("nck,nckt->nct", w, sig[:, near])
        for target, x in zip(out, (smooth @ sig, recon)):
            cue = x[..., 64:89].mean(-1) - x[..., 43:64].mean(-1)
            b = direction(x).reshape(n, 96)
            b = (b - b.mean(0)) / np.maximum(b.std(0), 1.0e-10) / np.sqrt(96)
            b *= np.repeat(np.where(cue.mean(0) < 0, -1.0, 1.0), 3)
            target[ii] = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1.0e-12)
    a, b, c = np.moveaxis(triples(eeg[ids])[0], -1, 0)
    odd = norm(np.stack((a, (b + c) / np.sqrt(2.0)), axis=-1), h, ids)
    return (*out, odd)


def edges(x):
    y = x - x.mean(2, keepdims=True)
    y /= np.linalg.norm(y, axis=2, keepdims=True)
    i, j = np.triu_indices(5, 1)
    return (y @ y.transpose(0, 2, 1))[:, i, j]


def connectivity(eeg, meta, names):
    q = [[names.index(c) for c in region.split()] for region in regions]
    assert sorted(i for group in q for i in group) == list(range(32))
    x = np.stack([np.mean(eeg[:, g], 1, dtype=np.float64) for g in q], 1)
    a, b = edges(x[:, :, :180]), edges(x[:, :, 180:])
    for key in np.unique(meta, axis=0):
        m = (meta == key).all(1)
        for v in (a, b):
            v[m] = (v[m] - v[m].mean(0)) / v[m].std(0)
    return a, b


def events(X):
    def band(low, high):
        return sosfiltfilt(butter(3, [low, high], btype="bandpass", output="sos", fs=256), X, axis=-1)

    slow = band(0.5, 4)
    index = np.full(X.shape[:2], -1, dtype=int)
    depth = np.zeros_like(index, dtype=float)
    for k, w in enumerate(slow.reshape(-1, 360)):
        starts = np.flatnonzero((w[:-1] >= 0) & (w[1:] < 0)) + 1
        ends = np.flatnonzero((w[:-1] < 0) & (w[1:] >= 0)) + 1
        for i, j in zip(starts, ends[ends > starts[0]] if len(starts) else []):
            if not 32 <= j - i <= 128:
                continue
            a = i + np.argmin(w[i:j])
            if 80 <= a < 280 and -w[a] > depth.flat[k]:
                index.flat[k] = a
                depth.flat[k] = -w[a]
    return index >= 0


def troughs(eeg, names):
    pick = [names.index(a) for a in ["F3", "Fz", "F4", "FC1", "FC2", "Cz", "CP1", "CP2", "P3", "Pz", "P4"]]
    batches = []
    for batch in np.array_split(eeg, 16):
        x = batch.astype(float)
        batches.append(events(x[:, pick] - x.mean(1, keepdims=True)))
    mask = np.concatenate(batches)
    return np.c_[mask[:, :6].mean(1), mask[:, 6:].mean(1)]
