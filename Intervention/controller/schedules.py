"""Commit to one replacement until the nominal quota paths meet."""

import numpy as np
from . import state as u

MODES = ("main", "resume", "bound")


def route(d, w, split, name, budget):
    q, short, long = [w[split + "_" + k] for k in ["main", "short", "long"]]
    risk = w[split + "_ref"]
    trace = np.zeros((len(d), 7))
    acts = np.zeros(len(d))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * budget / 100)
        for step, j in enumerate(ix):
            h = len(ix) - step
            nominal = u.at(short, j, r, h)
            pick = u.at(q, j, k, h)
            action = pick
            if k != r and name != "parent":
                source = {"main": long, "resume": short, "bound": q}[name]
                action = u.at(source, j, k, h)
                if abs((k - action) - (r - nominal)) > 1:
                    action = nominal
            assert 0 <= k - action <= h - 1
            acts[j] = action
            trace[j] = [k, h, action, action != pick, risk[j], r, nominal]
            k -= action
            r -= nominal
        assert k == r == 0
    return acts, trace, risk


def candidate(tr, te, ref, b):
    w = u.inputs(tr, te, ref, True)
    return u.run(tr, te, ref, b, w, route, MODES)
