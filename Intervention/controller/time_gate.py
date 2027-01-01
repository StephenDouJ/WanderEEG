"""Rebuild the three value models and the time gate with frozen covariance as the only input snapshot."""

from . import trajectory as u

src = u.u.load("forced")
waiting = u.u.load("displacement")
stop = u.u.load("skip")
option = u.u.load("continuation")
neighbors = u.u.load("matched")
time = u.u.load("holding")
MODES = ("main", "both", "safe", "wide", "either", "rank", "initial")


def fit(tr, te, w):
    w["init_price"] = src.a.price_table(w["tr_ref"])
    parts = (("tr", tr), ("te", te))
    src.train(tr, te, w)
    for s, d in parts:
        a, t, r = src.route(d, w, s, "main", 20)
        v = src.project(d, w, "intermediate", r, a, s == "tr")
        w[s + "_shadow"] = v
        w[s + "_score"] = src.project(d, w, "score0", v, w[s + "_nominal"], s == "tr")
    w["score_price"] = w["price_score0"]
    waiting.train(tr, te, w)
    stop.tables(w)
    option.train(tr, te, w)
    for s, d in parts:
        w[s + "_waiting_features"] = waiting.states(d, w, s)[2][0]
        w[s + "_interval_features"] = option.examples(d, w, s)[0][0]
        a, _, r = option.route(d, w, s, "solo", 20)
        w[s + "_teacher"] = src.project(d, w, "solo0", r, a, s == "tr")
        w[s + "_solo"] = w[s + "_teacher"]
    neighbors.train(tr, te, w)
    for s, d in parts:
        a, _, r = neighbors.route(d, w, s, "main", 20)
        w[s + "_teacher"] = src.project(d, w, "teacher", r, a, s == "tr")
    time.train(tr, te, w)


def route(d, w, s, name, budget):
    mode = {"main": "short", "both": "main"}.get(name, name)
    return time.route(d, w, s, mode, budget)


def candidate(tr, te, ref, b):
    w = src.cache(tr, te)
    fit(tr, te, w)
    return src.run(tr, te, ref, b, w, route, MODES)
