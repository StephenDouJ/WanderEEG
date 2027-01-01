"""Post-decision marginal value of carrying one more unit, with frozen immediate risk."""

from .state_store import stage
import numpy as np
from . import trajectory as u
from protocol import dataset

base = u.u.load("marginal")
a = base.a
MODES = ("main", "real", "soft", "raw", "rank", "initial")


def transfer(tr, te, w):
    p = int(te.person.iat[0])
    with stage("marginal") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        w["init_price"] = a.price_table(w["tr_ref"])
        for s, d in [("tr", tr), ("te", te)]:
            np.testing.assert_array_equal(w[s + "_idx"], old[s + "_idx"])
            act, _, raw = base.route(d, old, s, "soft", 20)
            w[s + "_rank"] = u.u.project(d, w, "teacher", raw, act, s == "tr")
        np.testing.assert_allclose(w["te_rank"], z["soft"], rtol=0, atol=1e-12)


def labels(d, w, st):
    x, i, k, old, h, gap = st
    meta = dataset()
    t = meta[meta.person.isin(d.person.unique())].reset_index(drop=True)
    np.testing.assert_array_equal(t[["person", "idx"]].values, w["tr_idx"])
    y = d.y.to_numpy()
    early = y * (t.lead.to_numpy() >= 2)
    w["early_fraction"] = early.sum() / y.sum()
    rewards = (y, early / w["early_fraction"], w["tr_rank"])
    price = w["tr_ref"][i] - gap
    return np.column_stack(
        [
            price - (v[i] - a.evaluate_policy(d.assign(y=v), i, k, old, h))
            for v in rewards
        ]
    )


def context(st):
    x = st[0]
    return x[:, 1:19]


def train(tr, te, w):
    transfer(tr, te, w)
    st = base.states(tr, w, "tr")
    ev = base.states(te, w, "te")
    y = labels(tr, w, st)
    w["targets"] = np.c_[st[1], st[2], y]
    base.fit(w, st, ev, y, (context(st), context(ev)))


def decide(v, name):
    ok, gap, hit, tim, soft, sd, ts, ss = v
    assert ok
    direction = 1 if gap < 0 else -1
    gain = direction * (gap + hit)
    early = direction * (gap + tim)
    actual = min(gain - sd, early - ts)
    smooth = direction * (gap + soft) - ss
    margin = {
        "main": min(actual, smooth),
        "real": actual,
        "soft": smooth,
        "raw": min(gain, early, direction * (gap + soft)),
    }[name]
    return int((direction > 0) == (margin > 0)), margin


def route(d, w, s, name, budget):
    ref = w[s + "_ref"]
    if name in ("parent", "initial", "rank"):
        act = w[s + "_" + {10: "low", 20: "nominal", 30: "high"}[budget]]
        return act, None, w[s + "_rank"] if name == "rank" else ref
    out = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = round(len(ix) * budget / 100)
        for t, j in enumerate(ix):
            h = len(ix) - t
            if k in (0, h):
                pick, margin = int(k == h), 0.0
            else:
                pick, margin = decide(w[s + "_q"][j, k], name)
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, margin > 0, ref[j], w[s + "_budget"][j], margin]
            out[j] = pick
            k -= pick
        assert k == 0
    return out, trace, w[s + "_rank"]


def candidate(tr, te, ref, b):
    w = u.cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
