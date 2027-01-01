"""Transfer proposal ranking while retaining the actual decisions of alignment."""

from .state_store import stage
import numpy as np
from . import trajectory as u

teacher = u.u.load("ledger")
MODES = ("main", "stable", "flips", "head", "initial")


def train(tr, te, w):
    p = int(te.person.iat[0])
    with stage("ledger") as z:
        old = {k[4:]: z[k] for k in z.files if k.startswith("fit_")}
        for s, d, key in [("tr", tr, "ref"), ("te", te, "main")]:
            np.testing.assert_array_equal(w[s + "_idx"], old[s + "_idx"])
            act = teacher.route(d, old, s, "main", 20)[0]
            w[s + "_shift"] = z[key] - w[s + "_ref"]
            w[s + "_changed"] = act - w[s + "_nominal"]
            w[s + "_head"] = 0.5 * (z[key] + w[s + "_ref"])


def route(d, w, s, name, budget):
    ref = w[s + "_ref"]
    if budget != 20:
        return w[s + ("_low" if budget == 10 else "_high")], None, ref
    a = w[s + "_nominal"]
    r = w[s + "_budget"]
    mask = w[s + "_changed"] != 0
    if name == "main":
        mask = np.ones(len(a), bool)
    if name == "stable":
        mask = ~mask
    if name in ("parent", "initial"):
        mask[:] = False
    risk = ref + np.where(mask, w[s + "_shift"], 0.0)
    if name == "head":
        risk = w[s + "_head"]
    h = np.zeros(len(a))
    for ix in d.groupby("person").indices.values():
        h[ix] = len(ix) - np.arange(len(ix))
    return a, np.c_[r, h, a, np.zeros(len(a)), risk, r, risk - ref], risk


def candidate(tr, te, ref, b):
    w = u.cache(tr, te)
    train(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
