"""Frozen wave change component. Operates on completed trials."""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from protocol import CACHE, DATA
from .common import weights
from . import wave_timing as parent


def turn(past, ix, rt, good):
    old = rt[: ix - 9][good[: ix - 9]]
    if len(past) < 3 or len(old) < 16:
        return False

    def rank(x):
        return np.mean(x[:-1] < x[-1]) + 0.5 * np.mean(x[:-1] == x[-1])

    if rank(past.go_var.to_numpy()) <= 0.75 or rank(past.go_mean.to_numpy()) >= 0.5:
        return False
    low, high = np.percentile(old, [20, 80])
    count = 0
    pair = False
    for k in range(ix - 9, ix):
        if not good[k]:
            count = 0
            pair = False
        elif rt[k] > high:
            return pair
        else:
            count = count + 1 if rt[k] < low else 0
            if count >= 2:
                pair = True
    return False


def wavechange(ix, rt, ok, signal, filt, w, ref, weight, center):
    indices = np.arange(ix - 9, ix)[ok[ix - 9 : ix]]
    if len(indices) < 4:
        return 0.0
    # Common stimulus average and a linear RT term fitted jointly, per sample.
    x = filt[indices]
    d = rt[indices] - np.mean(rt[indices])
    X = np.column_stack([np.ones(len(d)), d])
    y = x.reshape(len(x), -1)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    if d @ d < 1e-10:
        beta[1] *= (d @ d) / 1e-10
    resid = (y - X @ beta).reshape(x.shape)
    v = np.median(
        [np.corrcoef(a[:-8], b[8:])[0, 1] - np.corrcoef(b[:-8], a[8:])[0, 1] for a, b in resid]
    )
    sd, coef = w["wave_turn"][:, 0]
    lag = 0.125 * coef * np.clip(v / sd, -4, 4)
    vals = []
    for k in indices:
        c = int(np.rint(102.5 + 256 * rt[k]))
        if c < 128 or c + 128 > signal.shape[-1]:
            continue

        def spectrum(h):
            arr = np.hanning(128) * (h - h.mean())
            a = abs(np.fft.rfft(arr)) ** 2
            return np.log(max(np.mean(a[4:7]), 1e-7)) - np.log(
                max(np.mean(np.r_[a[2:4], a[8:16]]), 1e-7)
            )

        vals.append(spectrum(signal[k, 2, c : c + 128]) - spectrum(signal[k, 2, c - 128 : c]))
    if len(vals) < 4:
        return 0.0
    rank = 0.5 * np.sign(np.median(vals) - ref) @ weight
    sd, coef = w["wave_change"][:, 1]
    high = 0.125 * coef * np.clip(rank / sd, -4, 4)
    high *= abs(np.sign(np.array(vals) - center).sum()) / (len(vals) + 2)
    return np.sign(lag) * min(abs(high), abs(lag)) if high * lag > 0 else 0.0


def replay(d, p, w):
    prior = weights(p, "wave_timing")
    prior["ref_aux"] = weights(p, "corroboration")["ref"]
    b = parent.replay(d, p, prior)
    ref = prior["ref"]
    df = pd.read_csv(DATA / f"beh_{p}_sart.csv")
    rt = df["resp.rt"].to_numpy()
    good = ((df.trigger == 44) & (df["resp.corr"] == 1) & np.isfinite(rt)).to_numpy()
    with np.load(CACHE / "erp" / f"{p}.npz") as z:
        signal = z["erp"].astype(float)
    ok = good & (np.ptp(signal[:, 3], axis=1) <= 100.0)
    filt = sosfiltfilt(
        butter(2, [1, 7], fs=256, btype="bandpass", output="sos"), signal[:, ::2], axis=-1
    )[:, :, 103:295]
    people, base = w["rank_ref_change"].T
    assert p not in people
    inv, cts = np.unique(people, return_inverse=True, return_counts=True)[1:]
    weight = 1.0 / cts[inv]
    order = base.argsort()
    center = base[order][np.searchsorted(np.cumsum(weight[order]), 0.5 * weight.sum())]
    weight /= weight.sum()
    n = len(d)
    left = round(0.2 * n)
    grid = np.zeros((n + 1, left + 1))
    for h in range(1, n + 1):
        grid[h, 1:] = np.maximum(ref[:, None] + grid[h - 1, :-1], grid[h - 1, 1:]).mean(axis=0)
    scores = []
    last = -100
    for i, j in enumerate(d.idx):
        if j != last + 9:
            used = False
        last = j
        change = wavechange(j, rt, ok, signal, filt, w, base, weight, center)
        h = n - i
        if 0 < left < h:
            price = grid[h - 1, left] - grid[h - 1, left - 1]
            gap = b[i] - price
            change = np.clip(change, -abs(gap) * 0.5, abs(gap) * 0.5)
            if gap < -0.05 and not used and i >= 3 and turn(d.iloc[: i + 1], j, rt, good):
                change = price + 0.01 - b[i]
                used = True
            if gap >= 0:
                left -= 1
        elif left == h:
            left -= 1
        scores.append(np.clip(b[i] + change, 0.001, 0.999))
    return np.array(scores)
