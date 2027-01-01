"""Fold-local inputs and projection after the development freeze at combined."""

from .state_store import stage, load
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
M = load("combined")
a = M.a


def fresh(tr, te, base, p):
    with stage("combined") as z:
        w = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        frozen_train = z["ref"]
        frozen_test = z["main"]
    out, _, paths = M.scores(tr, base, w, True)
    np.testing.assert_allclose(out["main"], frozen_train, rtol=0, atol=1e-12)
    pack = {}
    for mode, s, d in [("tr", "train", tr), ("te", "eval", te)]:
        pack[mode + "_ref"] = frozen_train if mode == "tr" else frozen_test
        for name in ("main", "short", "long", "both"):
            path = paths[name][0] if mode == "tr" else w["path_" + name]
            pack[mode + "_" + name] = np.nan_to_num(path)
        pack[mode + "_risk"] = w["long_" + s]
        pack[mode + "_idx"] = np.c_[d.person, d.idx]
    return pack


def inputs(tr, te, ref, build=False):
    assert "y" not in te and tr.person.nunique() == 23 and te.person.nunique() == 1
    p = int(te.person.iloc[0])
    if build:
        data = fresh(tr, te, ref, p)
    else:
        with stage("schedules") as z:
            data = {
                k[4:]: z[k] for k in z.files if k.startswith(("fit_tr_", "fit_te_"))
            }
    for mode, d in [("tr", tr), ("te", te)]:
        np.testing.assert_array_equal(data[mode + "_idx"], np.c_[d.person, d.idx])
    return data


def project(d, w, kind, risk, act, fit):
    bounds = M.parent.bounds(d, act)
    if fit:
        price = w["init_price"]
        for _ in range(60):
            score = M.parent.project(risk, act, bounds, price, 0.0)
            newer = a.price_table(score)
            if np.max(np.abs(price - newer)) < 1.0e-9:
                break
            price = newer
        else:
            raise ArithmeticError("projection failed")
        w["price_" + kind] = price
    return M.parent.project(risk, act, bounds, w["price_" + kind], 0.0)


def at(q, j, k, h):
    if k in (0, h):
        return int(k == h)
    return int(q[j, k] >= 0)


def run(tr, te, ref, b, w, route, variants):
    w["init_price"] = a.price_table(w["tr_ref"])
    result = []
    for split, d, base in [("tr", tr, ref), ("te", te, b)]:
        raw = {"parent": w[split + "_ref"], "base": base}
        for name in variants:
            acts, state, score = route(d, w, split, name, 20)
            raw[name] = project(d, w, name, score, acts, split == "tr")
            if split == "te":
                w["score_" + name] = raw[name]
                if name == "main":
                    trace = state
        result.append(raw)
    return *result, trace, w


def other(d, w, budget, route, variants):
    return {
        "action_" + key: (
            w["te_ref"] if key == "parent" else w["score_" + key],
            route(d, w, "te", key, budget)[0],
        )
        for key in ("parent", *variants)
        if key != "main"
    }
