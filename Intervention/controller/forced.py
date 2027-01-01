"""Cost of forced missed events and false alarms on training continuations."""

import numpy as np
from . import trajectory as u

src = u.u.load("lagged")
cache = src.cache
anchor = src.anchor
base = src.base
MODES = ("main", "save", "spend", "net", "tail", "initial")


def extract(d, w, s):
    st = base.states(d, dict(w, **{s + "_ref": w[s + "_source"]}), s)
    x, i, k, _, h, gap = st
    a = w[s + "_q"][i, k]
    b = w["geo_" + s + "_q"][i, k]
    policy = np.array([anchor.decide(j, l, "main")[0] for j, l in zip(a, b)])
    ref = w[s + "_ref"][i]
    price = w["price_parent"][h[i] - 1, k - 1]
    f = np.c_[
        src.previous.context(st),
        ref,
        price,
        ref - price,
        policy,
        np.log(k),
        np.log(h[i] - k),
        a[:, 2:5],
        b[:, 2:5],
    ]
    return st, policy, f


def costs(d, st, policy):
    _, i, k, _, h, _ = st
    action = np.zeros((len(d), 14), int)
    action[i, k] = policy
    z = np.zeros((len(d), 14, 2))
    y = d.y.to_numpy()
    for ix in d.groupby("person").indices.values():
        v = np.zeros((14, 2))
        for j in ix[::-1]:
            n = min(h[j], 13)
            z[j, 1 : n + 1] = v[1 : n + 1] - v[:n]
            if h[j] <= 13:
                action[j, h[j]] = 1
            v[1 : n + 1] = v[np.arange(1, n + 1) - action[j, 1 : n + 1]]
            v[0, 0] += y[j]
            if h[j] <= 13:
                v[h[j], 1] += 1 - y[j]
    return z[i, k]


def train(tr, te, w):
    st, pol, x = extract(tr, w, "tr")
    ev, _, z = extract(te, w, "te")
    _, i, k, _, h, gap = st
    adv = base.a.evaluate_policy(tr, i, k, pol, h)
    price = w["price_parent"][h[i] - 1, k - 1]
    y = np.c_[adv - tr.y.to_numpy()[i] + price, costs(tr, st, pol)]
    w["tail_targets"] = np.c_[i, k, adv, y]
    buf = {"tr_group": w["tr_group"]}
    base.fit(buf, st, ev, y, (x, z))
    for key, val in buf.items():
        if key != "tr_group":
            w["tail_" + key] = val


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
                act, _ = anchor.decide(old, geo, "main")
                side = 1 - 2 * act
                q = w["tail_" + s + "_q"][j, k]
                net = side * (ref[j] - w["price_parent"][h - 1, k - 1] + q[2]) - q[5]
                safe = side * (q[3] + q[4]) - q[6] - q[7]
                margin = min(net, safe)
                if name == "tail":
                    margin = safe
                if name == "net":
                    margin = net
                if (name == "save" and not act) or (name == "spend" and act):
                    margin = 0.0
                pick = 1 - act if margin > 0 else act
            assert 0 <= k - pick < h
            trace[j] = [k, h, pick, margin > 0, ref[j], w[s + "_budget"][j], margin]
            out[j] = pick
            k -= pick
        assert k == 0
    return out, trace, ref


M = u.u.M
a = u.u.a


def project(d, w, kind, risk, act, fit):
    bounds = M.parent.bounds(d, act)
    if fit:
        price = w["init_price"]
        for _ in range(500):
            score = M.parent.project(risk, act, bounds, price, 0.0)
            newer = a.price_table(score)
            if np.max(np.abs(price - newer)) < 1.0e-9:
                break
            price = newer
        else:
            raise ArithmeticError((kind, np.max(abs(price - newer))))
        w["price_" + kind] = price
    return M.parent.project(risk, act, bounds, w["price_" + kind], 0.0)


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
