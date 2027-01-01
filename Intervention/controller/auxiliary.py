"""Learn independent option values around frozen outcomes, with training-only state-change targets."""

from .state_store import stage
from protocol import CACHE
from functools import lru_cache
import numpy as np
from . import trajectory as u

prior = u.u.load("outcomes")
base = prior.base
src = base.src
B = base.B
MODES = ("main", "control", "rt", "eeg", "both", "mean", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        p not in set(tr.person)
        and tr.person.nunique() == 23
        and "y" not in te
        and "lead" not in te
    )
    with stage("outcomes") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith(("fit_tr_", "fit_te_"))}
        w = {}
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            np.testing.assert_array_equal(old[s + "_idx"], np.c_[d.person, d.idx])
            w[s + "_idx"] = old[s + "_idx"]
            w[s + "_group"] = old[s + "_group"]
            w[s + "_rank"] = w[s + "_ref"] = z[key]
            for b in B:
                act, state, _ = prior.route(d, old, s, "main", b)
                w[s + "_a" + str(b)] = act
                w[s + "_b" + str(b)] = state[:, 0].astype(int)
    return w


@lru_cache(None)
def future(p):
    with np.load(CACHE / f"{p}.npz") as f:
        return f["axes"].mean(1)


def auxiliary(tr):
    out = []
    for p, j in zip(tr.person, tr.idx):
        go, bad, rt = base.raw(p)

        def state(k):
            ix = np.arange(k, k + 9)
            good = ix[go[ix] & ~bad[ix] & np.isfinite(rt[ix])]
            e = future(p)[ix]
            v = rt[good]
            return np.array(
                [
                    v.mean() if len(v) else np.nan,
                    v.std() if len(v) > 1 else np.nan,
                    e.mean(),
                    e.std(),
                ]
            )

        out.append(0.5 + 0.5 * np.sign(state(j) - state(j - 9)))
    return np.asarray(out)


def fit(tr, te, w):
    x = base.features(tr)
    z = base.features(te)
    target = base.outcomes(tr, w)
    extra = w["aux"] = auxiliary(tr)
    for tag, keep in [
        ("q", [0, 1, 2, 3]),
        ("control", []),
        ("rt", [0, 1]),
        ("eeg", [2, 3]),
    ]:
        y = np.c_[target, np.where(np.isin(np.arange(4), keep), extra, np.nan)]
        out = np.zeros((len(x), 2, y.shape[1]))
        hold = []
        for g in range(3):
            mask = w["tr_group"] != g
            mu = x[mask].mean(0)
            sd = x[mask].std(0).clip(1e-6)
            norm = lambda a: ((a - mu) / sd).clip(-3, 3)
            for j, seed in enumerate([526, 527]):
                net = base.learn(norm(x[mask]), y[mask], seed)
                for i, a in enumerate([mu, sd, *net]):
                    w[f"{tag}_net{g}_{seed}_{i}"] = a
                out[~mask, j] = base.sigmoid(src.base.a.predict(norm(x[~mask]), net))
                hold.append(base.sigmoid(src.base.a.predict(norm(z), net)))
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
    t = 2 + 4 * (budget // 10 - 1) + 2 * (1 - a)

    def margin(tag):
        q = w[s + "_" + tag][j]
        diff = (q[:, :2] - q[:, t : t + 2]) * (1 - 2 * a)
        return min(diff.mean(0)) if name == "mean" else diff.min()

    if name == "both":
        return min(margin("q"), margin("control"))
    return margin(name if name in ("control", "rt", "eeg") else "q")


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


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
