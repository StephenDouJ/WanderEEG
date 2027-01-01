"""Common causal references, strictly from the corresponding alignment outer fold."""

from .state_store import stage
import numpy as np
from . import state as u

R = u.R
src = u.load("alignment")
prices = u.load("reserve_price").prices


def pack(tr, te, old, train, test):
    w = {}
    for s, d, ref in [("tr", tr, train), ("te", te, test)]:
        if d is None:
            continue
        np.testing.assert_array_equal(old[s + "_idx"], np.c_[d.person, d.idx])
        for key in ("idx", "low", "high", "values", "review", "group"):
            w[s + "_" + key] = old[s + "_" + key]
        w[s + "_ref"] = ref
        a, st, _ = src.route(d, old, s, "main", 20)
        w[s + "_nominal"] = a
        w[s + "_budget"] = st[:, 0].astype(int)
        w[s + "_oldbudget"] = st[:, 5].astype(int)
    w["anchor_price"] = old["price_main"]
    return w


def cache(tr, te):
    assert "y" not in te and len(te.person.unique()) == 1 and tr.person.nunique() == 23
    p = int(te.person.iat[0])
    assert p not in set(tr.person)
    with stage("alignment") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        w = pack(tr, te, old, z["ref"], z["main"])
        np.testing.assert_array_equal(w["te_nominal"], z["state"][:, 2])
    return w


def tables(tr, w):
    act = w["tr_nominal"].astype(bool)
    length = np.zeros(len(tr), int)
    for ix in tr.groupby("person").indices.values():
        r = w["tr_budget"][ix]
        length[ix] = np.where(act[ix], r, len(ix) - np.arange(len(ix)) - r)
    for i in range(4):
        m = w["tr_group"] != i
        for key, chosen, score in [
            ("buy", ~act, w["tr_ref"]),
            ("sell", act, 1 - w["tr_ref"]),
        ]:
            w[key + str(i)] = prices(score[m & chosen], length[m & chosen])


def run(tr, te, ref, b, w, route, modes):
    return u.run(tr, te, ref, b, w, route, modes)


def extra(d, w, budget, route, modes):
    return u.other(d, w, budget, route, modes)
