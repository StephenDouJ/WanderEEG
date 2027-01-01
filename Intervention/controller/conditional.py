"""Distinguish causal changes in action at a common remaining budget from path dependence."""

from .state_store import stage
import numpy as np
from . import trajectory as u

dp = u.u.load("deviation").dp
MODES = (
    "main",
    "sameold",
    "samenew",
    "both",
    "history",
    "plain",
    "price",
    "dp",
    "rank",
    "initial",
)


def train(tr, te, w):
    u.tables(tr, w)
    p = int(te.person.iat[0])
    with stage("advance") as z:
        w["price_transfer"] = z["fit_price_main"]
        for s, k in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_teacher"] = z[k]
            w[s + "_stop"] = z["fit_" + s + "_stop"]
            w[s + "_new"] = z["fit_" + s + "_new"]
    for s, d in [("tr", tr), ("te", te)]:
        votes = []
        for fraction in (0.1, 0.3):
            ledger = np.zeros((len(d), 7))
            for ix in d.groupby("person").indices.values():
                old = new = round(fraction * len(ix))
                for t, j in enumerate(ix):
                    h = len(ix) - t
                    a = dp(w[s + "_ref"][j], w["anchor_price"], h, old)
                    b = dp(w[s + "_teacher"][j], w["price_transfer"], h, new)
                    c = dp(w[s + "_ref"][j], w["anchor_price"], h, new)
                    e = dp(w[s + "_teacher"][j], w["price_transfer"], h, old)
                    ledger[j] = [
                        b - a,
                        0 < old < h and 0 < new < h,
                        old,
                        new,
                        e - a,
                        b - c,
                        w[s + "_teacher"][j] - w[s + "_ref"][j],
                    ]
                    old -= a
                    new -= b
                assert old == new == 0
            votes.append(ledger)
        w[s + "_votes"] = np.column_stack(votes)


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
            margin = 0.0
            assert r == w[s + "_budget"][j] and abs(k - r) <= 1
            if k < r and a:
                mu, early, sd, sd2 = w[s + "_stop"][j]
                margin = min(mu - sd, early - sd2)
                if name == "price":
                    margin = 1 - risk[j] - w["sell" + g][r - 1, 0]
                if name == "dp":
                    pick = dp(risk[j], w["anchor_price"], h, k)
                elif r == 1 or margin > 0:
                    pick = 0
                reason = 2
            elif k > r and not a:
                margin = risk[j] - w["buy" + g][h - r - 1, 0]
                if h - r == 1 or margin >= 0:
                    pick = 1
                reason = 2
            elif k == r and 0 < r < h and name not in ("initial", "parent", "rank"):
                hi, hf, old, new, old_diff, new_diff, shift = w[s + "_votes"][j, 7:]
                local = old_diff > 0 and new_diff > 0
                margin = shift
                trigger = {
                    "main": local and shift > 0,
                    "sameold": old_diff > 0,
                    "samenew": new_diff > 0,
                    "both": local,
                    "history": not local,
                    "plain": True,
                    "dp": local and shift > 0,
                    "price": local and shift > 0,
                }[name]
                if not a and hi > 0 and hf and trigger:
                    pick = 1
                    reason = 1
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, reason == 1, risk[j], r, margin]
            out[j] = pick
            k -= pick
            r -= a
        assert k == r == 0
    return out, trace, risk if name in ("parent", "initial") else w[s + "_teacher"]


def candidate(tr, te, ref, b):
    w = u.cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
