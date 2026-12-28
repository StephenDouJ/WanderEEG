"""Frozen timing component. Operates on completed trials."""

import numpy as np
from .common import source, signal, lower, weights, Bellman
from . import opportunity as parent


def replay(d, p, w):
    assert "y" not in d and all(d.person == p)
    par = weights(p, "opportunity")
    b = parent.replay(d, p, par)

    go, bad, rt = source(p)
    valid, _, x, _ = signal(p)
    n = len(d)
    left = free = round(0.2 * n)
    v = Bellman(par["ref"], n)
    out = []
    marks = []
    eligible = []
    used = False
    old = None
    for i, r in enumerate(d.itertuples()):
        h = n - i
        j = r.idx
        start = j - 9
        score = b[i]
        flag = False
        price = v[h - 1, left] - v[h - 1, left - 1] if h > left > 0 else 0.0
        local = bool(old is not None and old.idx == start)
        advance = h > left > 0 and score < price
        minute = x[:j, :, :102]
        ok = go[:j] & ~bad[:j] & np.isfinite(rt[:j])
        pre = (
            ok
            & (np.ptp(minute[:, -1], axis=1) <= 100)
            & (np.ptp(minute[:, :6], axis=2) <= 150).all(1)
        )
        good = pre[start:].sum() >= 4 and pre[:start].sum() >= 16
        qualifies = good and valid[start:j].sum() < 4 and valid[:start].sum() >= 16
        proposal = advance and not r.miss and not (local and old.miss) and qualifies
        eligible.append(bool(proposal))
        if proposal and not used:
            dev = []
            for mode in range(3):
                pairs = []
                for k in np.flatnonzero(ok):
                    l = 0 if mode == 0 else 103 if mode == 1 else int(round(102.5 + rt[k] * 256))
                    stop = l + 102 if mode else 360
                    if mode == 2 and (l < 103 or stop > 360):
                        continue
                    pairs.append((k, int(np.ptp(x[k, -1, l:stop]) > 100)))
                now = [pair for pair in pairs if pair[0] >= start]
                history = [pair for pair in pairs if pair[0] < start]
                if len(now) < 3 or len(history) < 16:
                    dev.append(0.0)
                    continue
                expected = []
                for k, _ in now:
                    chosen = sorted(history, key=lambda z: abs(rt[z[0]] - rt[k]))[:16]
                    expected.extend(a for _, a in chosen)
                dev.append(np.mean([a for _, a in now]) - np.mean(expected))
            vec = np.array(
                [
                    h / n,
                    left / h,
                    score - price,
                    r.history,
                    r.go_dev,
                    r.go_var,
                    r.go_diff,
                    local,
                    r.last_err,
                    *dev,
                ]
            )
            recent = rt[start:j][ok[start:j]]
            history = rt[:start][ok[:start]]
            m0 = np.median(history)
            s = max(0.01, 1.4826 * np.median(abs(history - m0)))
            m1 = np.median(recent)
            diff = abs(m1 - m0) / s
            disp = abs(1.4826 * np.median(abs(recent - m1)) / s - 1.0)
            h1 = np.exp(-diff - disp)
            val = lower(
                np.r_[vec, h1, min(3.0, diff), min(3.0, disp), h1 * np.asarray(dev)],
                w["coef_timing_0"],
            )
            if val > 0:
                offset = np.clip(val, 0.0001, 0.05)
                score += -vec[2] + offset
                flag = used = True
        if h == left or (h > left > 0 and not advance):
            left -= 1
        old = r
        marks.append(flag)
        if h > free > 0:
            reserve = v[h - 1, free] - v[h - 1, free - 1]
            delta = w["tabnew_0"][n, h, free]
            take = score >= reserve
            if abs(score - reserve) <= 2 * abs(delta):
                score += delta
            free -= int(take)
        elif free == h:
            free -= 1
        out.append(score)
    assert left == free == 0
    return np.array(out)
