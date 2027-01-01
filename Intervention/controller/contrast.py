"""Separate non-tied option gains and losses, preserving full trajectories for evaluation."""

from .state_store import stage
import numpy as np
from . import trajectory as u

prev = u.u.load("auxiliary")
base = prev.base
src = base.src
B = base.B
MODES = ("main", "tie", "lower", "hit", "early", "late", "rank", "initial")


def cache(tr, te):
    w = prev.cache(tr, te)
    with stage("distill") as z:
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank"] = z[key]
    return w


def labels(tr, w):
    v = base.outcomes(tr, w)[:, :2]
    y = np.full((len(tr), 12), np.nan)
    for k, b in enumerate(B):
        for a in (0, 1):
            l = w["ends"][:, 2 * k + 1 - a]
            ok = (l >= 0) & (w["tr_a" + str(b)] == a)
            t = 4 * k + 2 * a
            y[ok, t : t + 2] = (1 - 2 * a) * (v[ok] - v[l[ok]])
    w["changes"] = y
    return y


def fit(tr, te, w):
    x = base.features(tr)
    z = base.features(te)
    y = labels(tr, w)
    for tag, target in [
        ("q", np.where(y == 0, np.nan, (y + 1) / 2)),
        ("tie", (y + 1) / 2),
    ]:
        out = np.full((len(x), 6, 12), np.nan)
        hold = []
        for r, init in enumerate((1703, 1709, 1721)):
            people = np.random.default_rng(init).permutation(np.unique(tr.person))
            w["split" + str(r)] = people
            for g, group in enumerate(np.array_split(people, 3)):
                mask = ~np.isin(tr.person, group)
                mu = x[mask].mean(0)
                sd = x[mask].std(0).clip(1e-6)
                norm = lambda a: ((a - mu) / sd).clip(-3, 3)
                for j, seed in enumerate([526, 527]):
                    net = base.learn(norm(x[mask]), target[mask], seed)
                    for i, val in enumerate([mu, sd, *net]):
                        w[f"{tag}_net{r}_{g}_{seed}_{i}"] = val
                    out[~mask, 2 * r + j] = base.sigmoid(
                        src.base.a.predict(norm(x[~mask]), net)
                    )
                    if g == r:
                        hold.append(base.sigmoid(src.base.a.predict(norm(z), net)))
        assert np.isfinite(out).all() and len(hold) == 6
        w["tr_" + tag] = out
        w["te_" + tag] = np.stack(hold, 1)


def train(tr, te, w):
    fit(tr, te, w)
    w["freeprice"] = src.a.price_table(w["tr_q"][:, :, 0].mean(1))
    for b in B:
        plan = w["tr_a" + str(b)]
        act = route(tr, w, "tr", "main", b)[0]
        w["oofgain" + str(b)] = np.array(
            [
                [p, np.sum(act[i] != plan[i]), (act[i] - plan[i]) @ tr.y.values[i]]
                for p, i in tr.groupby("person").indices.items()
            ]
        )


def propose(w, s, j, budget, a, name):
    t = 4 * (budget // 10 - 1) + 2 * a
    q = w[s + ("_tie" if name == "tie" else "_q")][j, :, t : t + 2] - 0.5
    if name == "lower":
        return min(q.mean(0) - q.std(0))
    if name == "hit":
        return q[:, 0].min()
    return q.min()


def route(d, w, s, name, budget):
    tag = str(budget)
    plan = w[s + "_a" + tag]
    rank = w[s + "_rank"]
    if name in ("parent", "initial"):
        return plan, None, w[s + "_ref"]
    if name == "rank":
        return plan, None, rank
    raw = w[s + "_q"][:, :, 0].mean(1)
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            a = pick = int(plan[j])
            margin = 0.0
            b = w[s + "_b" + tag][j]
            if name == "free":
                pick = int(k > 0 and (k == h or raw[j] >= w["freeprice"][h - 1, k - 1]))
            elif k == b:
                if 0 < k < h and not (
                    a and name == "early" or not a and name == "late"
                ):
                    margin = propose(w, s, j, budget, a, name)
                    if margin > 0:
                        pick = 1 - a
            elif k < b and a:
                pick = 0
            elif k > b and not a:
                pick = 1
            trace[j] = [k, h, pick, pick != a, raw[j], b, margin]
            out[j] = pick
            k -= pick
            assert 0 <= k < h and (name == "free" or abs(k - b + a) <= 1)
        assert k == 0
    return out, trace, raw if name == "free" else rank
