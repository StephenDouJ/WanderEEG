"""Visual search. Regional dependence, scalp-map recurrence and source templates."""

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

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


def bias(z):
    f = np.fft.rfft(z, axis=-1) / 96
    h = f[..., 1:-1]
    v = 2 * abs(h) ** 2
    t = f[..., -1:].real ** 2
    power = 0.5 * (v @ v.swapaxes(-1, -2)) + 2 * (t @ t.swapaxes(-1, -2))
    # sum 4 Re(a*conj(b))^2 = 2 sum |a|^2 |b|^2 + 2 Re sum a^2 conj(b^2)
    u = h * h
    return power + 0.5 * (v @ v.swapaxes(-1, -2)) + 2 * (u @ u.swapaxes(-1, -2).conj()).real, power


def normalize(x, ids, meta):
    d = np.zeros((len(meta), x.shape[1]))
    for h in np.unique(meta[ids, :2], axis=0):
        idx = (meta[ids, :2] == h).all(1)
        v = x[idx]
        s = v.std(0)
        assert s.min() > 1.0e-10
        d[ids[idx]] = (v - v.mean(0)) / s / np.sqrt(x.shape[1])
    return d


def regional_change(eeg, meta):
    ids = np.flatnonzero(meta[:, 2] == 1)
    v = eeg[ids, :, 7:199]
    waves = (
        np.stack([v[:, g].mean(1, dtype=float) for g in groups], 1)
        .reshape(-1, 8, 2, 96)
        .transpose(0, 2, 1, 3)
    )
    z = ndtri(rankdata(waves, axis=-1, method="average") / 97.0)
    z -= z.mean(-1, keepdims=True)
    sd = z.std(-1, keepdims=True)
    assert sd.min() > 1.0e-10
    z /= sd

    def cross(a):
        return a @ a.swapaxes(-1, -2) / 96

    def terms(a):
        r = cross(a)
        q = cross(a**2 - 1)
        return r, q, 2 * r**2

    _, q, g = terms(z)
    bias_term, _ = bias(z)
    a, b = np.triu_indices(8, 1)
    excess = q - g + bias_term
    return normalize(excess[:, 1, a, b] - excess[:, 0, a, b], ids, meta)


def scalp_distance(eeg, meta):
    """RBF distances between three pre-stimulus and eight later scalp-map blocks."""
    ids = np.flatnonzero(meta[:, 2] == 1)
    batches = []
    for idx in np.array_split(ids, (len(ids) + 23) // 24):
        v = eeg[idx, :, 7:359].astype(float).transpose(0, 2, 1)
        v -= v.mean(-1, keepdims=True)
        x = v / np.linalg.norm(v, axis=-1, keepdims=True)
        kernel = np.exp(x @ x.swapaxes(1, 2) - 1.0)
        m = kernel.reshape(len(x), 11, 32, 11, 32).mean((2, 4))
        diag = np.diagonal(m, axis1=1, axis2=2)
        distance = diag[:, :3, None] + diag[:, None, 3:] - 2 * m[:, :3, 3:]
        batches.append(distance.reshape(len(x), 24))
    return normalize(np.concatenate(batches), ids, meta)


def _standard(x, width):
    sd = x.std(axis=0)
    if not np.all(sd > 1.0e-12):
        raise ValueError("Feature variance too small for visit standardization")
    return (x - x.mean(axis=0)) / sd / np.sqrt(width)


def _pack(bank):
    """Within each post/early section, place odd time differences after level."""
    mid = bank[0]
    odd = (bank[8] - bank[-8]) / 2.0
    return np.column_stack((mid[:, :32], odd[:, :32], mid[:, 32:], odd[:, 32:])) / np.sqrt(2.0)


def _maps(eeg, groups):
    n = len(eeg)
    original = np.empty((n, 32))
    raw, matched = {}, {}
    for offset in (0, -8, 8):
        raw[offset] = np.empty((n, 64))
        matched[offset] = np.empty((n, 64))
        for idx in groups:
            segment = eeg[idx, :, 39 + offset : 295 + offset].astype(float)
            wave = segment.reshape(len(idx), 32, 16, 16).mean(-1).transpose(0, 2, 1)
            wave -= wave.mean(-1, keepdims=True)
            wave /= np.linalg.norm(wave, axis=-1, keepdims=True)
            dots, masks = [], []
            for start in (4, 0):
                a = wave[:, start : start + 4]
                b = wave[:, start + 4 : start + 12]
                dots.append(np.einsum("nic,njc->nij", a, b).reshape(len(idx), 32))
                # Match against eight observed positions and eight units of null mass.
                kernel = np.exp((a @ b.transpose(0, 2, 1)) * np.sqrt(31.0))
                masks.append((kernel / (kernel.sum(-1, keepdims=True) + 8.0)).reshape(len(idx), 32))
            if offset == 0:
                original[idx] = _standard(dots[0] - dots[1], 32)
            raw[offset][idx] = np.column_stack([_standard(x, 32) for x in dots])
            matched[offset][idx] = _standard(np.column_stack(masks), 32)
    return original, _pack(raw), _pack(matched)


def _erp(eeg, h):
    # Only VS uses these templates. Rows in their own source fold stay zero.
    ids = np.flatnonzero(h[:, 2] == 1)
    meta = h[ids]
    visits = [np.flatnonzero((meta[:, :2] == u).all(1)) for u in np.unique(meta[:, :2], axis=0)]
    signals = eeg[ids, :, 103:335].astype(float)
    wave = signals.reshape(len(ids), 32, 58, 4).mean(-1).transpose(0, 2, 1)
    wave -= wave.mean(-1, keepdims=True)
    times = np.arange(4, 54, 10)[:, None] + np.arange(10)
    result = np.zeros((5, len(h), 10))
    for source in range(5):
        train = [v for v in visits if meta[v[0], 9] == source]
        if len(train) != 12:
            raise ValueError("Expected twelve VS visits in each template source")
        template = np.mean([wave[v].mean(axis=0) for v in train], axis=0)
        fitted = []
        for t in times:
            local = template[t]
            derivative = (template[t - 1] - template[t + 1]) / 2.0
            design = np.column_stack((local.ravel(), derivative.ravel()))
            projection = np.linalg.solve(design.T @ design, design.T)
            fitted.append(wave[:, t].reshape(len(ids), 320) @ projection.T)
        amplitude, change = np.stack(fitted, axis=1).transpose(2, 0, 1)
        raw = np.column_stack((amplitude, np.abs(change)))
        for v in visits:
            if meta[v[0], 9] != source:
                result[source, ids[v]] = _standard(raw[v], 10)
    return result


def response_maps(eeg, h, names):
    """Return A_base, B_odd, B_nullrow and erp_absolute in the original row order."""
    if eeg.shape != (len(h), 32, 360) or h.shape[1] < 10 or len(names) != 32:
        raise ValueError("Expected main.inputs arrays with 32 channels and fold column 9")
    groups = [np.flatnonzero((h[:, :3] == u).all(1)) for u in np.unique(h[:, :3], axis=0)]
    if len(groups) != 120:
        raise ValueError("Expected 120 distinct (subject, visit, task) groups")
    a, b, m = _maps(eeg, groups)
    return {"A_base": a, "B_odd": b, "B_nullrow": m, "erp_absolute": _erp(eeg, h)}
