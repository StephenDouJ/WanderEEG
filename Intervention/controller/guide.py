"""Allocate in both directions around the frozen reserve_price path."""

import numpy as np
from . import path as u

MODES = ("main", "early", "late", "single", "initial")


def train(tr, te, w):
    u.tables(tr, w)


def route(d, w, s, name, budget):
    risk = w[s + "_ref"]
    nom = w[s + "_nominal"]
    if budget != 20:
        return w[s + ("_low" if budget == 10 else "_high")], None, risk
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(0.2 * len(ix))
        g = str(w[s + "_group"][ix[0]])
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = int(nom[j])
            pick = a
            reason = 0
            assert r == w[s + "_budget"][j]
            margin = 0.0
            if name not in ("parent", "initial"):
                if k == 0 or k == h:
                    pick = int(k == h)
                    reason = 3
                elif (k > r and not a) or (k < r and a):
                    left = abs(k - r)
                    n = r if a else h - r
                    val = 1 - risk[j] if a else risk[j]
                    margin = val - w[("sell" if a else "buy") + g][n - 1, left - 1]
                    if margin >= 0:
                        pick = 1 - a
                        reason = 2
                elif 0 < r < h and 0 < w[s + "_oldbudget"][j] < h:
                    now, wait, sd = w[s + "_values"][j, :3]
                    c, f = w[s + "_review"][j, :2]
                    margin = (
                        (1 - 2 * a) * (now - wait)
                        - sd
                        - abs(risk[j] - w["anchor_price"][h - 1, r - 1])
                    )
                    sign = (1 - 2 * a) * (c - f) > 0
                    allowed = (name != "early" or not a) and (name != "late" or a)
                    if allowed and margin > 0 and (sign or name == "single"):
                        pick = 1 - a
                        reason = 1
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, reason == 1, risk[j], r, margin]
            out[j] = pick
            k -= pick
            r -= a
        assert k == r == 0
    return out, trace, risk
