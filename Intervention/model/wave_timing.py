"""Frozen wave timing component. Operates on completed trials."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from protocol import CACHE, DATA
from .common import weights, auxiliary
from . import eeg_history
from . import corroboration as parent


def restore_primary(d, p):
    prior = eeg_history.replay(d, weights(p, "eeg_history"))
    aux = auxiliary(p, d.idx)
    ref = weights(p, "corroboration")
    return parent.replay(prior, aux, ref["parent_ref"], ref["cut_aux"]), aux, ref["ref"]


def waves(d, p, w):
    df = pd.read_csv(DATA / f"beh_{p}_sart.csv")
    go = (df.trigger.eq(44) & df["resp.corr"].eq(1)).values
    filt = butter(2, [1, 7], fs=256, btype="bandpass", output="sos")
    with np.load(CACHE / "erp" / f"{p}.npz") as z:
        t = z["t"] / 512
        erp = z["erp"].astype(float)

    def event(x, limit):
        h = sosfiltfilt(filt, x)
        q = 1 + np.where(np.diff((h < 0).astype(int)) > 0)[0]
        for l, r in zip(q, q[1:]):
            if 64 <= r - l <= 256 and -min(h[l:r]) > max(h[l:r]) and np.ptp(h[l:r]) >= limit:
                return True
        return False

    def avg(ids):
        return np.mean([t[y] - t[x] for x, y in combinations(ids, 2)])

    vals = []
    for j in d.idx:
        good = [u for u in range(j - 9, j) if go[u] and np.ptp(erp[u, 3]) <= 100]
        if len(good) < 4:
            vals.append(0.0)
            continue
        back = [u for u in good if event(erp[u, 2], w["cut_back"][0, 1])]
        front = [u for u in good if event(erp[u, 0], w["cut_front"][0, 0])]
        adjacent = lambda v: sum(y - x == 1 for x, y in zip(v, v[1:]))
        n = len(good)
        k = len(back)
        raw = adjacent(back) - adjacent(good) * k * (k - 1) / (n * (n - 1))
        spread = 0.0
        if len(front) >= 2:
            last = front[-1]
            options = [i for i in good if i < last]
            spread = avg(front) - np.mean(
                [avg((*u, last)) for u in combinations(options, len(front) - 1)]
            )
        evidence = np.clip([raw / w["wave_back"][1, 0], spread / w["wave_front"][1, 5]], -4, 4)
        vals.append(0.125 * (evidence @ w["pair_pair"][0]))
    return np.array(vals)


def replay(d, p, w):
    b, m, ref = restore_primary(d, p)
    n = len(b)
    cap = left = round(0.2 * n)
    grid = np.zeros((n + 1, cap + 1))
    for h in range(1, n + 1):
        grid[h, 1:] = np.maximum(ref[:, None] + grid[h - 1, :-1], grid[h - 1, 1:]).mean(axis=0)
    rank = waves(d, p, w)
    score = b.copy()
    total = np.zeros(16)
    seen = 0
    spent = False
    base_sum = aux_sum = 8 * 0.33
    for i, row in enumerate(d.itertuples()):
        h = n - i
        corr = rank[i]
        if 0 < left < h:
            gap = b[i] - (grid[h - 1, left] - grid[h - 1, left - 1])
            if gap < 0:
                x = np.array(
                    [
                        b[i],
                        m[i],
                        h / n,
                        left / h,
                        gap,
                        row.last_err,
                        row.go_mean,
                        row.go_var,
                        row.go_diff,
                        row.miss,
                        row.level,
                        row.shift,
                        row.slope,
                        row.variation,
                        b[i] - base_sum / (i + 8),
                        m[i] - aux_sum / (i + 8),
                    ]
                )
                if not spent and m[i] >= 0.8:

                    def value(v):
                        mu, sd, co = np.split(v[1:], 3)
                        center = (mu * 4 + total) / (4 + seen)
                        return v[0] + np.dot(np.clip((x - center) / sd, -3, 3), co)

                    conservative = min(value(a) - value(c) for a, c in w["heads_head"][1:])
                    if conservative > 0:
                        corr = 0.5 * min(conservative, ref.std())
                        spent = True
                total += x
                seen += 1
            else:
                left -= 1
                spent = False
        elif h == left:
            left -= 1
            spent = False
        score[i] = np.clip(b[i] + corr, 0.001, 0.999)
        base_sum += b[i]
        aux_sum += m[i]
    return score
