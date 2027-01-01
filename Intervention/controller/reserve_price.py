"""Development-selected paired delay rule. Global inner gain gate is an ablation only."""

from .state_store import stage
import numpy as np
from . import state as u

src = u.load("joint")
MODES = ("main", "gated", "raw", "locked", "checked_locked", "unchecked", "initial")


def prices(x, remain=None, strength=8):
    L = 42
    K = 13
    v = np.zeros((L + 1, K + 1))
    for h in range(1, L + 1):
        future = np.maximum(v[h - 1, :K] + x[:, None], v[h - 1, 1:])
        avg = future.mean(0)
        if remain is not None and np.any(remain == h):
            ix = remain == h
            avg = (future[ix].sum(0) + strength * avg) / (ix.sum() + strength)
        v[h, 1:] = avg
    return np.diff(v, axis=1)


def train(tr, te, w):
    p = int(te.person.iloc[0])
    with stage("joint") as z:
        for s in ["tr", "te"]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_values"] = z["fit_" + s + "_values"]
    with stage("online") as z:
        for s in ["tr", "te"]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_review"] = z["fit_" + s + "_values"]
    idle = np.zeros(len(tr), bool)
    length = np.zeros(len(tr), int)
    for ix in tr.groupby("person").indices.values():
        r = round(0.2 * len(ix))
        for t, j in enumerate(ix):
            a = u.at(w["tr_main"], j, r, len(ix) - t)
            length[j] = len(ix) - t - r
            idle[j] = not a
            r -= a
    groups = np.array_split(
        np.random.default_rng(497).permutation(tr.person.unique()), 3
    )
    g = np.zeros(len(tr), int)
    for i, group in enumerate(groups):
        held = np.isin(tr.person.values, group)
        g[held] = i
        keep = ~held & idle
        sample = w["tr_rank493"][keep]
        w[f"wait{i}"] = prices(sample, length[keep])
        w[f"local{i}"] = prices(sample, length[keep], 0)
        w[f"pool{i}"] = prices(sample)
    w["tr_group"] = g
    w["te_group"] = np.full(len(te), 3)
    w["wait3"] = prices(w["tr_rank493"][idle], length[idle])
    w["local3"] = prices(w["tr_rank493"][idle], length[idle], 0)
    w["pool3"] = prices(w["tr_rank493"][idle])


def route(d, w, s, name, budget):
    q = w[s + "_main"]
    score = w[s + "_ref"] if name == "parent" else w[s + "_rank493"]
    use = (
        name in ("raw", "checked_locked", "locked", "unchecked")
        or name == "main"
        or (name == "gated" and w["enabled"].item())
    )
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * budget / 100)
        table = w["wait" + str(w[s + "_group"][ix[0]])]
        locked = name in ("locked", "checked_locked")
        protect = name not in ("unchecked", "locked")
        for t, j in enumerate(ix):
            h = len(ix) - t
            usual = u.at(q, j, k, h)
            shadow = u.at(q, j, r, h)
            pick = usual
            margin = 0.0
            if name != "parent":
                if budget != 20:
                    pick = int(w[s + ("_low" if budget == 10 else "_high")][j])
                elif use:
                    if shadow and 0 < r < h and k < h and (k == r or not locked):
                        now, wait, sd = w[s + "_values"][j, :3]
                        margin = wait - now - abs(q[j, r]) - sd
                        other = w[s + "_review"][j]
                        pick = int(margin <= 0 or (protect and other[1] <= other[0]))
                    elif k > r and not locked:
                        slots = k - r
                        time = h - r
                        if shadow:
                            pick = 1
                        elif slots == time:
                            pick = 1
                        else:
                            margin = score[j] - table[time - 1, slots - 1]
                            pick = int(margin >= 0)
                    if not locked:
                        assert k - pick >= r - shadow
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
