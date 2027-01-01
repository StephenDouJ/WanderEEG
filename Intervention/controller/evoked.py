"""Use causal regional evoked response contrast in opportunity ranking."""

from .state_store import stage
import numpy as np
from . import state as u

MODES = ("main", "rank", "act", "guard")


def context(d, w, split, budget):
    expert = w[split + "_expert" + str(budget)]
    q = w[split + "_main"]
    risk = w[split + "_ref"]
    records = []
    returns = []
    for ix in d.groupby("person").indices.values():
        left = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            k = left
            alt = int(expert[j])
            left -= alt
            if not (0 < k < h):
                continue
            default = u.at(q, j, k, h)
            alt = 1 - default
            records.append((j, k, alt, h, q[j, k]))
            if split == "tr":
                assert "y" in d
                x = k - default
                z = k - alt
                ret = int(d.y.iat[j]) * (alt - default)
                for l in ix[t + 1 :]:
                    left_h = int(ix[-1] - l + 1)
                    pick = u.at(q, l, x, left_h)
                    changed = u.at(q, l, z, left_h)
                    ret += int(d.y.iat[l]) * (changed - pick)
                    x -= pick
                    z -= changed
                    if x == z:
                        break
                assert x == z
                returns.append(ret)
                assert int(ret) == (2 * alt - 1) * (int(d.y.iat[j]) - int(d.y.iat[l]))
                w["opportunities"].append((j, int(l)))
        assert left == 0
    inputs = np.array(records, dtype=float).reshape(-1, 5)
    j, k, alt, h, g = inputs.T
    j = j.astype(int)
    x = np.c_[
        alt,
        k / h,
        h / 42,
        g,
        risk[j],
        d.history.values[j],
        d.last_err.values[j],
        d.miss.values[j],
        d.go_dev.values[j],
        d.go_diff.values[j],
        d.level.values[j],
        d.variation.values[j],
        d.slope.values[j],
    ]
    return j, x, np.asarray(returns)


def fit_switch(tr, te, w):
    for split, d in [("tr", tr), ("te", te)]:
        sets = [context(d, w, split, b) for b in (10, 20, 30)]
        if split == "tr":
            x = np.vstack([v[1] for v in sets])
            r = np.concatenate([v[2] for v in sets])
            w["mu"] = x.mean(0)
            w["sd"] = x.std(0).clip(1e-7)
            net = u.a.learn(
                ((x - w["mu"]) / w["sd"]).clip(-3, 3),
                np.c_[r.clip(0), (-r).clip(0)],
                469,
            )
            for i, v in enumerate(net):
                w["net" + str(i)] = v
            w["training_counts"] = np.array(
                [(r > 0).sum(), (r == 0).sum(), (r < 0).sum()]
            )
        for budget, (j, x, _) in zip((10, 20, 30), sets):
            adv = np.zeros(len(d))
            a, b = u.a.predict(((x - w["mu"]) / w["sd"]).clip(-3, 3), net).T
            adv[j] = a - b
            w[split + "_gain" + str(budget)] = adv


def pair_features(d):
    t = (2 * np.arange(360) - 205) / 512.0
    out = np.zeros((len(d), 9))
    for p, ix in d.groupby("person").indices.items():
        prev = None
        for row in ix:
            j = int(d.idx.iat[row])
            x, good, no, rt, valid = u.M.prior.group(p, j)
            if not valid:
                continue
            contrast = x[no][0] - np.median(x[good], axis=0)
            feat = []
            for ch in [[13, 14, 15, 16, 17], [7, 31, 22], [4, 30, 25]]:
                v = contrast[ch].mean(0)
                v -= v[(t >= -0.2) & (t < 0)].mean()
                first = v[(t >= 0.18) & (t < 0.32)].mean()
                last = v[(t >= 0.32) & (t < 0.56)].mean()
                feat.extend([first, last, last - first])
            value = np.asarray(feat)
            if prev is None:
                prev = value
            out[row] = value - prev
            prev = 0.8 * prev + 0.2 * value
    return out


def fit_pairs(tr, te, w):
    j, l = np.asarray(w.pop("opportunities")).T
    X = pair_features(tr)
    w["pm"] = X.mean(0)
    w["ps"] = X.std(0).clip(1e-7)
    x = ((X - w["pm"]) / w["ps"]).clip(-3, 3)
    residual = tr.y.to_numpy() - w["tr_ref"]
    dx = x[j] - x[l]
    dy = residual[j] - residual[l]

    def solve(mask):
        z = dx[mask]
        return np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * len(z), z.T @ dy[mask])

    w["pcoef"] = solve(np.ones(len(j), bool))
    fit = np.zeros(len(x))
    for p, ix in tr.groupby("person").indices.items():
        fit[ix] = x[ix] @ solve(tr.person.to_numpy()[j] != p)
    w["tr_adjust"] = 0.1 * fit.clip(-0.1, 0.1)
    w["te_adjust"] = 0.1 * (
        ((pair_features(te) - w["pm"]) / w["ps"]).clip(-3, 3) @ w["pcoef"]
    ).clip(-0.1, 0.1)


def route(d, w, split, name, budget):
    q = w[split + "_main"]
    risk = w[split + "_ref"]
    change = w[split + "_adjust"]
    if name in ("main", "rank"):
        risk = risk + change
    expert = w[split + "_expert" + str(budget)]
    adv = w[split + "_gain" + str(budget)]
    acts = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * budget / 100)
        active = budget == 10 and name != "parent"
        for t, j in enumerate(ix):
            h = len(ix) - t
            ref = u.at(q, j, k, h)
            alt = int(expert[j])
            support = change[j] * (1 - 2 * ref) > 0
            switch = (
                k == r
                and adv[j] > 0
                and (
                    (name in ("main", "act") and support)
                    or (name == "guard" and ref != alt)
                )
            )
            action = alt if active else (1 - ref if switch else ref)
            assert 0 <= k - action < h
            acts[j] = action
            trace[j] = [k, h, action, action != ref, risk[j], r, adv[j]]
            k -= action
            r -= alt
        assert k == r == 0
    return acts, trace, risk


def candidate(tr, te, ref, b):
    w = u.inputs(tr, te, ref)
    p = int(te.person.iloc[0])
    with stage("interruption") as z:
        weights = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
    for key, d, s in [("tr", tr, ref), ("te", te, b)]:
        for budget in (10, 20, 30):
            w[key + "_expert" + str(budget)] = u.M.parent.roll(d, s, weights, budget)[
                "main"
            ][0]
    w["opportunities"] = []
    fit_switch(tr, te, w)
    fit_pairs(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
