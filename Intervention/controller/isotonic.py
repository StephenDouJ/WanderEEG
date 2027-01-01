"""Isotonic projection along remaining quota, never across time."""

from .state_store import stage
import numpy as np
from . import trajectory as u
from scipy.optimize import isotonic_regression

base = u.u.load("value")
MODES = ("main", "cont", "interval", "vote", "rank", "initial")


def pav(x):
    return x if (np.diff(x) >= 0).all() else isotonic_regression(x).x


def cache(tr, te):
    p = int(te.person.iat[0])
    assert p not in set(tr.person) and "y" not in te and "lead" not in te
    with stage("value") as z:
        w = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        w["init_price"] = u.u.a.price_table(w["tr_ref"])
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], np.c_[d.person, d.idx])
            act, _, raw = base.route(d, w, s, "soft", 20)
            w[s + "_transfer"] = u.u.project(d, w, "transfer", raw, act, s == "tr")
            w[s + "_anchor"] = w[s + "_ref"]
            w[s + "_ref"] = z[key]
    return w


def train(tr, te, w):
    for s, d in [("tr", tr), ("te", te)]:
        q = w[s + "_q"]
        score = np.zeros((*q.shape[:2], 4))
        for j in range(len(d)):
            k = np.flatnonzero(q[j, :, 0])
            if len(k) == 0:
                continue
            v = q[j, k]
            gap = v[:, 1]
            mu = gap[:, None] + v[:, 2:5]
            sd = v[:, 5:]
            iso = lambda a: np.column_stack([pav(col) for col in a.T])
            fitted = iso(mu)
            cont = mu.copy()
            cont[:, 2] = fitted[:, 2]

            def rule(low, hi):
                return np.where(gap < 0, np.min(low, axis=1), np.max(hi, axis=1))

            score[j, k, 0] = rule(fitted - sd, fitted + sd)
            score[j, k, 1] = rule(cont - sd, cont + sd)
            score[j, k, 2] = rule(iso(mu - sd), iso(mu + sd))
            score[j, k, 3] = (
                pav(
                    np.where(
                        gap < 0, rule(mu - sd, mu + sd) > 0, rule(mu - sd, mu + sd) >= 0
                    ).astype(float)
                )
                - 0.5
            )
        w[s + "_mono"] = score


def route(d, w, s, name, budget):
    if name in ("parent", "initial", "rank"):
        out, trace, _ = base.route(
            d, {**w, s + "_ref": w[s + "_anchor"]}, s, "main", budget
        )
        return out, trace, w[s + "_transfer"] if name == "rank" else w[s + "_ref"]
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            if k in (0, h):
                pick, margin = int(k == h), 0.0
            else:
                assert w[s + "_q"][j, k, 0]
                margin = w[s + "_mono"][j, k, MODES.index(name)]
                pick = int(margin > 0 or (margin == 0 and w[s + "_q"][j, k, 1] >= 0))
            trace[j] = [
                k,
                h,
                pick,
                margin > 0,
                w[s + "_ref"][j],
                w[s + "_budget"][j],
                margin,
            ]
            out[j] = pick
            k -= pick
        assert k == 0
    return out, trace, w[s + "_transfer"]


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
