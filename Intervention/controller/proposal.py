"""Transfer proposal ranking while retaining the actual decisions of reserve_price."""

import numpy as np
from . import path as u

teacher = u.u.load("guide")
MODES = ("main", "allwin", "open", "close", "initial")


def train(tr, te, w):
    u.tables(tr, w)
    w["init_price"] = u.u.a.price_table(w["tr_ref"])
    for s, d in [("tr", tr), ("te", te)]:
        acts, state, risk = teacher.route(d, w, s, "main", 20)
        teacher_score = u.u.project(d, w, "teacher", risk, acts, s == "tr")
        w[s + "_shift"] = teacher_score - risk
        w[s + "_changed"] = acts - w[s + "_nominal"]
        w[s + "_proposal"] = state[:, 3].copy()


def route(d, w, s, name, budget):
    ref = w[s + "_ref"]
    if budget != 20:
        return w[s + ("_low" if budget == 10 else "_high")], None, ref
    a = w[s + "_nominal"]
    r = w[s + "_budget"]
    mask = w[s + "_changed"] != 0
    if name == "allwin":
        mask = np.ones(len(a), bool)
    if name == "open":
        mask &= w[s + "_proposal"] > 0
    if name == "close":
        mask &= w[s + "_proposal"] == 0
    if name in ("parent", "initial"):
        mask[:] = False
    risk = ref + np.where(mask, w[s + "_shift"], 0.0)
    h = np.zeros(len(a))
    for ix in d.groupby("person").indices.values():
        h[ix] = len(ix) - np.arange(len(ix))
    return a, np.c_[r, h, a, np.zeros(len(a)), risk, r, risk - ref], risk
