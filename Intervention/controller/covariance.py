"""Change in log-volume per channel relative to the individual's earlier covariance."""

from .state_store import stage
from protocol import CACHE
import numpy as np
from functools import lru_cache
from model.common import source
from protocol import DEV
from . import trajectory as u

previous = u.u.load("value")
base = previous.base
MODES = ("main", "pre", "post", "solo", "instant", "rank", "initial")


def cache(tr, te):
    p = int(te.person.iat[0])
    assert (
        tr.person.nunique() == 23
        and p not in set(tr.person)
        and "y" not in te
        and "lead" not in te
    )
    with stage("value") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        w = {"anchor_price": old["anchor_price"], "targets": old["targets"]}
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            np.testing.assert_array_equal(old[s + "_idx"], np.c_[d.person, d.idx])
            for tag in ("idx", "values", "review", "group", "q"):
                w[s + "_" + tag] = old[s + "_" + tag]
            w[s + "_ref"] = z[key]
            w[s + "_source"] = old[s + "_ref"]
            for name, b in [("low", 10), ("nominal", 20), ("high", 30)]:
                action, state, _ = previous.route(d, old, s, "main", b)
                w[s + "_" + name] = action
                if b == 20:
                    w[s + "_budget"] = state[:, 0].astype(int)
    with stage("isotonic") as z:
        for s, key in [("tr", "ref"), ("te", "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], z["fit_" + s + "_idx"])
            w[s + "_rank"] = z[key]
    return w


@lru_cache(None)
def trial_cov(p):
    assert p in DEV
    x = np.load(CACHE / "signals" / f"{p}.npy", mmap_mode="r")
    go, bad, rt = source(p)
    keep = go & ~bad & np.isfinite(rt) & (np.ptp(x, axis=2).max(1) < 180)
    regions = np.stack(
        [
            x[:, ix, :].mean(1, dtype=float)
            for ix in ([13, 14, 15, 16, 17], [7, 31, 22], [4, 30, 25])
        ],
        1,
    )
    trial = []
    for t in [5, 111]:
        y = regions[:, :, t : t + 96]
        y = y - y.mean(2, keepdims=True)
        trial.append((y @ y.transpose(0, 2, 1)) / 95)
    return np.stack(trial, 1), keep


@lru_cache(None)
def geometry(p, j):
    c, m = trial_cov(p)
    ix = np.flatnonzero(m[:j])
    prev = ix[(ix >= j - 63) & (ix < j - 9)]
    cur = ix[ix >= j - 9]
    if len(prev) < 8 or len(cur) < 4:
        return np.zeros(2)

    def reg(a):
        v = c[a].mean(0)
        return (
            0.9 * v
            + 0.1
            * np.trace(v, axis1=1, axis2=2).clip(1.0e-5)[:, None, None]
            * np.eye(3)
            / 3
        )

    sb, b = np.linalg.slogdet(reg(prev))
    sc, c0 = np.linalg.slogdet(reg(cur))
    assert (sb == 1).all() and (sc == 1).all()
    return (c0 - b) / 3.0


def train(tr, te, w):
    src = dict(w, tr_ref=w["tr_source"], te_ref=w["te_source"])
    st = base.states(tr, src, "tr")
    ev = base.states(te, src, "te")
    np.testing.assert_array_equal(w["targets"][:, :2], np.c_[st[1], st[2]])
    for s, d in [("tr", tr), ("te", te)]:
        w[s + "_geo"] = np.stack(
            [geometry(int(p), int(j)) for p, j in zip(d.person, d.idx)]
        )
    for tag, cols in [
        ("pre", slice(0, 1)),
        ("post", slice(1, 2)),
        ("geo", slice(None)),
    ]:
        buf = {"tr_group": w["tr_group"]}
        x = tuple(
            np.c_[previous.context(a), w[s + "_geo"][a[1], cols]]
            for s, a in [("tr", st), ("te", ev)]
        )
        base.fit(buf, st, ev, w["targets"][:, 2:], x)
        for k, v in buf.items():
            if k != "tr_group":
                w[tag + "_" + k] = v
    # Only the immediate-reward control uses a separate head on the two new features.
    g = w["tr_group"]
    out = np.zeros((len(tr), 2))
    hold = []
    for i in range(3):
        val = g == i
        x = w["tr_geo"]
        y = tr.y.to_numpy() - w["tr_source"]
        y = (
            y
            - tr.groupby("person").y.transform("mean").to_numpy()
            + tr.assign(v=w["tr_source"])
            .groupby("person")
            .v.transform("mean")
            .to_numpy()
        )
        mu = x[~val].mean(0)
        sd = x[~val].std(0).clip(1.0e-6)
        z = lambda x: ((x - mu) / sd).clip(-3, 3)
        preds = []
        for seed in (526, 527):
            model = base.a.learn(z(x[~val]), y[~val], seed)
            for pos, a in enumerate([mu, sd, *model]):
                w[f"instant_net{i}_{seed}_{pos}"] = a
            preds.append(base.a.predict(z(x[val]), model).ravel())
            hold.append(base.a.predict(z(w["te_geo"]), model).ravel())
        out[val] = np.c_[np.mean(preds, 0), np.std(preds, 0)]
    w["tr_instant"] = out
    w["te_instant"] = np.c_[np.mean(hold, 0), np.std(hold, 0)]


def decide(old, v, name):
    parent, _ = previous.decide(old, "main")
    ok, gap, hit, early, soft, sd, ts, ss = v
    assert ok
    direction = 1 - 2 * parent
    val = min(
        direction * (gap + hit) - sd,
        direction * (gap + early) - ts,
        direction * (gap + soft) - ss,
    )
    if name != "solo":
        val = min(val, direction * (gap + old[4]))
    return int(1 - parent if val > 0 else parent), val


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
                old = w[s + "_q"][j, k]
                if name == "instant":
                    mu, sd = w[s + "_instant"][j]
                    fresh = old.copy()
                    fresh[1] += np.sign(mu) * max(0.0, abs(mu) - sd)
                    pick, margin = previous.decide(fresh, "main")
                else:
                    tag = name if name in ("pre", "post") else "geo"
                    pick, margin = decide(old, w[tag + "_" + s + "_q"][j, k], name)
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, margin > 0, ref[j], w[s + "_budget"][j], margin]
            out[j] = pick
            k -= pick
        assert k == 0
    return out, trace, w[s + "_rank"]


def candidate(tr, te, ref, b):
    w = cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
