"""Hold all proposals fixed. Vary only the horizon estimator."""

from .state_store import stage
import numpy as np
from . import trajectory as u

old = u.u.load("time_gate")
src = old.src
base = src.base
MODES = ("main", "fresh", "pair1", "pair2", "pair3", "strict", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        tr.person.nunique() == 23
        and p not in set(tr.person)
        and "y" not in te
        and "lead" not in te
    )
    with stage("time_gate") as z:
        w = {"times": z["fit_times"], "price_parent": z["fit_price_main"]}
        for b in (10, 20, 30):
            w[f"table_score_{b}"] = z[f"fit_table_score_{b}"]
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            for tag in (
                "idx",
                "group",
                "score",
                "teacher",
                "low",
                "high",
                "nominal",
                "map",
                "interval_features",
            ):
                w[s + "_" + tag] = z["fit_" + s + "_" + tag]
            for tag in ("new", "opt", "time"):
                w[tag + "_" + s + "_q"] = z["fit_" + tag + "_" + s + "_q"]
            w[s + "_ref"] = z[key]
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
    return w


def fit(w, y, seed0, name, features=None):
    x, z = (
        features
        if features is not None
        else (w["tr_interval_features"], w["te_interval_features"])
    )
    i = w["tr_map"][:, 0]
    idx = i * 3 + w["tr_map"][:, 2] // 10 - 1
    g = w["tr_group"][i]
    out = np.zeros((len(x), y.shape[1] * 2))
    hold = []
    for group in range(3):
        mask = g != group
        mu = x[mask].mean(0)
        sd = x[mask].std(0).clip(1e-6)
        norm = lambda f: ((f - mu) / sd).clip(-3, 3)
        preds = []
        for seed in (seed0, seed0 + 1):
            net = base.learn(norm(x[mask]), y[mask], idx[mask], seed)
            for j, a in enumerate([mu, sd, *net]):
                w[f"{name}_net{group}_{seed}_{j}"] = a
            preds.append(base.a.predict(norm(x[~mask]), net))
            hold.append(base.a.predict(norm(z), net))
        out[~mask] = np.c_[np.mean(preds, 0), np.std(preds, 0)]
    for s, pred in [("tr", out), ("te", np.c_[np.mean(hold, 0), np.std(hold, 0)])]:
        w[name + "_" + s] = pred


def train(tr, te, w):
    span = w["times"][:, 2]
    y = np.c_[1.0 * (span <= 1) - 0.5, 1.0 * (span <= 2) - 0.5, -np.log(span)]
    for k in range(3):
        fit(w, y, 1101 + 2 * k, "pair" + str(k + 1))
    for s in ("tr", "te"):
        j, k, b = w[s + "_map"].T
        w[s + "_packed"] = 3 * j + b // 10 - 1
        w[s + "_seeds"] = np.column_stack(
            [w["time_" + s + "_q"][w[s + "_packed"], k, 2]]
            + [w[f"pair{t}_" + s][:, 0] for t in range(1, 4)]
        )


def route(d, w, s, name, budget):
    if name in ("initial", "parent"):
        a, t, _ = old.route(d, w, s, "main", budget)
        return a, t, w[s + "_ref"]
    x = w[s + "_seeds"]
    v = {"main": x.mean(1), "strict": x.min(1), "fresh": x[:, 1:].mean(1)}.get(name)
    if v is None:
        v = x[:, int(name[-1])]
    q = w["time_" + s + "_q"].copy()
    q[w[s + "_packed"], w[s + "_map"][:, 1], 2] = v
    a, t, _ = old.route(d, dict(w, **{"time_" + s + "_q": q}), s, "main", budget)
    return a, t, w[s + "_ref"]
