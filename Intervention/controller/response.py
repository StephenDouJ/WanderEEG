"""Joint stimulus/response prediction from prefix-only Go history; paired Monte Carlo critic."""

from .state_store import stage
from functools import lru_cache
import numpy as np
from . import state as u
from model.common import source
from protocol import DEV

MODES = ("main", "stim", "plain", "agree")
agent = u.load("action_pair")


def hats(t, peaks):
    return np.maximum(1 - np.abs(t[..., None] - peaks) / 0.10, 0)


@lru_cache(None)
def signals(p):
    assert p in DEV
    eeg = u.M.prior.scalp(p)
    go, bad, rt = source(p)
    t = (2 * np.arange(360) - 205) / 512.0
    sample = np.arange(82, 350, 3)
    tt = t[sample]
    s = hats(tt, np.arange(0, 1.01, 0.1))
    n = s.shape[1]
    A = np.eye(n + 9) * 16.0
    b = np.zeros((n + 9, 3))
    result = {}
    nprev = 0
    for j in range(9, len(go) + 1, 9):
        ix = np.arange(j - 9, j)
        ok = go[ix] & ~bad[ix] & np.isfinite(rt[ix]) & (rt[ix] > 0.15) & (rt[ix] < 0.8)
        x = eeg[ix]
        ok &= np.ptp(x, axis=2).max(axis=1) < 180.0
        Y = x[ok].astype(float)
        feats = np.zeros((2, 12))
        if len(Y) > 0:
            y = np.stack(
                [
                    Y[:, ch].mean(1)[:, sample]
                    for ch in [[13, 14, 15, 16, 17], [7, 31, 22], [4, 30, 25]]
                ],
                2,
            )
            rel = tt[None, :] - rt[ix[ok], None]
            basis = np.concatenate(
                [
                    np.broadcast_to(s, (len(Y), *s.shape)),
                    hats(rel, np.arange(-4, 5) / 10),
                ],
                axis=2,
            )
            if len(Y) >= 4 and nprev >= 12:
                for r, m in enumerate([n + 9, n]):
                    estimate = basis[:, :, :m] @ np.linalg.solve(A[:m, :m], b[:m])
                    errors = y - estimate
                    windows = []
                    for clock, lo, hi in [
                        (tt, 0.16, 0.32),
                        (tt, 0.32, 0.55),
                        (rel, -0.16, 0.0),
                        (rel, 0, 0.16),
                    ]:
                        mask = np.broadcast_to((clock >= lo) & (clock < hi), rel.shape)
                        windows.append(
                            np.median(
                                (errors * mask[:, :, None]).sum(1)
                                / mask.sum(1)[:, None].clip(1),
                                axis=0,
                            )
                        )
                    feats[r] = np.concatenate(windows)
            X = basis.reshape(-1, n + 9)
            A += X.T @ X
            b += X.T @ y.reshape(-1, 3)
            nprev += len(Y)
        result[j] = feats
    return result


def data(d, w, split):
    rows = np.stack([signals(int(p))[int(j)] for p, j in zip(d.person, d.idx)])
    out = []
    for budget in (10, 20, 30):
        nominal = np.zeros(len(d))
        for ix in d.groupby("person").indices.values():
            k = round(len(ix) * budget / 100)
            for step, j in enumerate(ix):
                act = u.at(w[split + "_main"], j, k, len(ix) - step)
                nominal[j] = act
                k -= act
            assert k == 0
        w[split + "_expert" + str(budget)] = nominal
        j, x, y = agent.context(d, w, split, budget)
        out.append((j, x, y, rows[j]))
    return out


def fit(tr, te, w):
    records = {"tr": data(tr, w, "tr"), "te": data(te, w, "te")}
    for a, name in enumerate(("main", "stim", "plain")):

        def view(x, v):
            return np.c_[x, v[:, a, :]] if a < 2 else x

        z = np.vstack([view(x, v) for _, x, _, v in records["tr"]])
        r = np.concatenate([y for _, _, y, _ in records["tr"]])
        mu = z.mean(0)
        sd = z.std(0).clip(1e-7)
        net = u.a.learn(
            ((z - mu) / sd).clip(-3, 3), np.c_[r.clip(0), (-r).clip(0)], 477
        )
        for i, x in enumerate([mu, sd, *net]):
            w[f"{name}_reg{i}"] = x
        for split, d in [("tr", tr), ("te", te)]:
            for budget, (j, x, _, v) in zip([10, 20, 30], records[split]):
                g, l = u.a.predict(((view(x, v) - mu) / sd).clip(-3, 3), net).T
                y = np.zeros(len(d))
                y[j] = g - l
                if a < 2:
                    y[j[~np.any(v[:, a, :] != 0, axis=1)]] = 0.0
                w[split + name + str(budget)] = y
    w["te_features"] = np.stack(
        [signals(int(p))[int(j)] for p, j in zip(te.person, te.idx)]
    )


def route(d, w, split, name, budget):
    q = w[split + "_main"]
    risk = w[split + "_ref"] if name == "parent" else w[split + "_distill"]
    nominal = w[split + "_expert" + str(budget)]
    key = "main" if name in ("agree", "parent") else name
    adv = w[split + key + str(budget)]
    if name == "agree":
        adv = np.minimum(adv, w[split + "stim" + str(budget)])
    acts = np.zeros(len(d))
    trace = np.zeros((len(d), 7))
    for ix in d.groupby("person").indices.values():
        k = r = round(len(ix) * budget / 100)
        for step, j in enumerate(ix):
            h = len(ix) - step
            current = u.at(q, j, k, h)
            chosen = current
            if name != "parent":
                if budget == 10:
                    chosen = int(w[split + "_low"][j])
                elif k == r and adv[j] > 0:
                    chosen = 1 - current
            assert 0 <= k - chosen < h
            acts[j] = chosen
            trace[j] = [k, h, chosen, chosen != current, risk[j], r, adv[j]]
            k -= chosen
            r -= int(nominal[j])
        assert k == r == 0
    return acts, trace, risk


def candidate(tr, te, ref, b):
    w = u.inputs(tr, te, ref)
    p = int(te.person.iloc[0])
    with stage("delay_score") as z:
        for split in ("tr", "te"):
            np.testing.assert_array_equal(w[split + "_idx"], z["fit_" + split + "_idx"])
            w[split + "_distill"] = z["fit_" + split + "_distill"]
            w[split + "_low"] = z["fit_" + split + "_expert10"]
    fit(tr, te, w)
    return u.run(tr, te, ref, b, w, route, MODES)
