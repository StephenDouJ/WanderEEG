"""Estimate the additional value of current versus lagged EEG scale with matched inputs."""

from .state_store import stage
import numpy as np
from . import trajectory as u

anchor = u.u.load("covariance")
previous = anchor.previous
base = anchor.base
MODES = ("main", "innovation", "zero", "lag", "fresh", "lagblind", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        tr.person.nunique() == 23
        and p not in set(tr.person)
        and "y" not in te
        and "lead" not in te
    )
    with stage("covariance") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        w = {
            "anchor_price": old["anchor_price"],
            "targets": old["targets"],
            "price_parent": old["price_main"],
        }
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            np.testing.assert_array_equal(old[s + "_idx"], np.c_[d.person, d.idx])
            for tag in ("idx", "values", "review", "group", "q", "geo", "source"):
                w[s + "_" + tag] = old[s + "_" + tag]
            w[s + "_ref"] = z[key]
            w[s + "_rank"] = old[s + "_rank"]
            w["geo_" + s + "_q"] = old["geo_" + s + "_q"]
            for name, b in [("low", 10), ("nominal", 20), ("high", 30)]:
                action, state, _ = anchor.route(d, old, s, "main", b)
                w[s + "_" + name] = action
                if b == 20:
                    w[s + "_budget"] = state[:, 0].astype(int)
    return w


def train(tr, te, w):
    src = dict(w, tr_ref=w["tr_source"], te_ref=w["te_source"])
    st = base.states(tr, src, "tr")
    ev = base.states(te, src, "te")
    np.testing.assert_array_equal(w["targets"][:, :2], np.c_[st[1], st[2]])
    for s, d in [("tr", tr), ("te", te)]:
        geo = w[s + "_geo"]
        lag = np.zeros_like(geo)
        for ix in d.groupby("person").indices.values():
            consecutive = np.diff(d.idx.to_numpy()[ix]) == 9
            lag[ix[1:][consecutive]] = geo[ix[:-1][consecutive]]
        w[s + "_lag"] = lag
        w[s + "_zero"] = np.zeros_like(geo)
        w[s + "_innovation"] = geo - lag
    for tag in ("zero", "lag", "innovation"):
        buf = {"tr_group": w["tr_group"]}
        x = tuple(
            np.c_[previous.context(a), w[s + "_" + tag][a[1]]]
            for s, a in [("tr", st), ("te", ev)]
        )
        base.fit(buf, st, ev, w["targets"][:, 2:], x)
        for key, value in buf.items():
            if key != "tr_group":
                w[tag + "_" + key] = value


def route(d, w, s, name, budget):
    ref = w[s + "_ref"]
    if name in ("parent", "initial"):
        act = w[s + "_" + {10: "low", 20: "nominal", 30: "high"}[budget]]
        return act, None, ref
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            if k in (0, h):
                pick, margin = int(k == h), 0.0
            else:
                old = w[s + "_q"][j, k]
                geo = w["geo_" + s + "_q"][j, k]
                default, _ = anchor.decide(old, geo, "main")
                if name in ("lag", "zero", "innovation", "fresh"):
                    tag = "geo" if name == "fresh" else name
                    pick, margin = anchor.decide(
                        old, w[tag + "_" + s + "_q"][j, k], "main"
                    )
                else:
                    v = w["innovation_" + s + "_q"][j, k]
                    control = w[("lag" if name == "main" else "zero") + "_" + s + "_q"][
                        j, k
                    ]
                    direction = 1 - 2 * default
                    margin = min(
                        np.min(direction * (v[1] + v[2:5]) - v[5:]),
                        direction * (geo[1] + geo[4]),
                        direction * (v[4] - control[4]),
                    )
                    pick = 1 - default if margin > 0 else default
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, margin > 0, ref[j], w[s + "_budget"][j], margin]
            out[j] = pick
            k -= pick
        assert k == 0
    return out, trace, w[s + "_rank"]
