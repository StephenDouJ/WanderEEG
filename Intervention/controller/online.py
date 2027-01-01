"""Causal feedback on resolved pairs. At most one open pair per nominal decision type."""

from .state_store import stage
import numpy as np
from . import state as u
from model.common import source

MODES = ("main", "raw", "current", "future", "initial")


def online(d, w, s, prior):
    q = w[s + "_main"]
    out = prior.copy()
    log = np.zeros((len(d), 3))
    index = d.idx.to_numpy()
    for person, ix in d.groupby("person").indices.items():
        go, bad, _ = source(person)
        sums = np.zeros((2, 2))
        n = np.zeros(2)
        pending = {}
        k = round(0.2 * len(ix))
        previous = None
        for t, j in enumerate(ix):
            h = len(ix) - t
            if previous is not None and pending:
                left = index[previous]
                right = left + 9
                assert right <= index[j] and (~go[left:right]).sum() == 1
                outcome = int(bad[left:right][~go[left:right]][0])
                for side in list(pending):
                    p = pending[side]
                    if p["now"] is None:
                        p["now"] = outcome
                    p["future"] += p["debit"] * outcome
                    if p["r"] == p["l"]:
                        sums[side] += np.array([p["now"], p["future"]]) - p["est"]
                        n[side] += 1
                        del pending[side]
            a = u.at(q, j, k, h)
            if 0 < k < h:
                offset = sums[a] / (8 + n[a])
                out[j, :2] += offset
                log[j] = [n[a], *offset]
                if a not in pending:
                    pending[a] = dict(
                        now=None, future=0, debit=0, r=k, l=k - 1, est=prior[j, :2]
                    )
            for p in pending.values():
                if p["now"] is not None:
                    ar = u.at(q, j, p["r"], h)
                    al = u.at(q, j, p["l"], h)
                    p["debit"] = ar - al
                    p["r"] -= ar
                    p["l"] -= al
            previous = j
            k -= a
    w[s + "_log"] = log
    return out


def train(tr, te, w):
    p = int(te.person.iloc[0])
    with stage("centered") as z:
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_prior"] = z["fit_" + s + "_values"]
            w[s + "_values"] = online(d, w, s, w[s + "_prior"])


def route(d, w, s, name, budget):
    q = w[s + "_main"]
    score = w[s + "_ref"] if name == "parent" else w[s + "_rank493"]
    vals = w[s + "_values"]
    use = name in ("raw", "current", "future") or (
        name == "main" and w["enabled"].item()
    )
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            usual = u.at(q, j, k, h)
            shadow = u.at(q, j, r, h)
            pick = usual
            margin = 0.0
            if name != "parent":
                if budget != 20:
                    pick = int(w[s + ("_low" if budget == 10 else "_high")][j])
                elif use and k == r and 0 < k < h:
                    now, wait, disagree = vals[j]
                    if name == "current":
                        wait = w[s + "_prior"][j, 1]
                    if name == "future":
                        now = w[s + "_prior"][j, 0]
                    margin = (1 - 2 * usual) * (now - wait) - abs(q[j, k])
                    margin -= disagree
                    if margin > 0:
                        pick = 1 - usual
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, pick != usual, score[j], r, margin]
            out[j] = pick
            k -= pick
            r -= shadow
        assert k == r == 0
    return out, trace, score


def calibrate(tr, w):
    base = route(tr, w, "tr", "parent", 20)[0]
    proposal = route(tr, w, "tr", "raw", 20)[0]
    diff = proposal - base
    y = tr.y.to_numpy()
    items = []
    for ix in tr.groupby("person").indices.values():
        delta = diff[ix]
        items.append(
            [
                sum(delta > 0),
                sum(y[ix][delta > 0]),
                sum(y[ix][delta < 0]),
                y[ix] @ delta,
            ]
        )
    w["inner"] = np.array(items)
    w["enabled"] = np.array(y @ diff > 0)


def cache(tr, te, ref):
    w = u.inputs(tr, te, ref)
    p = int(te.person.iloc[0])
    with stage("regularized") as z:
        for s, key in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank486"] = z[key]
            for x in ["low", "high"]:
                w[s + "_" + x] = z["fit_" + s + "_" + x]
    with stage("delayed_rank") as z:
        for s, key in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank493"] = z[key]
    return w


def candidate(tr, te, ref, b):
    w = cache(tr, te, ref)
    train(tr, te, w)
    calibrate(tr, w)
    return u.run(tr, te, ref, b, w, route, MODES)
