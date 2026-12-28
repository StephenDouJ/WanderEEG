"""Re-run the pre-specified gate ablations and conditional training-person deletion."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from protocol import DEV, CACHE, HERE, dataset
from model.common import allocate, weights, auxiliary
from model import timing
from model.fit import prep, replay, solve, predict, raw, track, prices, adjust, table


def fold(d, p):
    tr = d[d.person != p].drop(columns=["lead", "total_errors"])
    te = d[d.person == p].drop(columns=["lead", "total_errors", "y"])
    ref = weights(p, "timing")["ref"]
    med = weights(p, "corroboration")["med_ref"]
    score = timing.replay(te, p, weights(p, "timing"))
    left = prep(tr, ref, ref, med)
    right = prep(te, score, ref, auxiliary(p, te.idx))
    _, _, st, x, ok, *_ = left
    _, h, group = replay(tr, ref)
    q = tr.person.values
    wait = st[:, 1] == 0
    curves = solve(x, tr.y.values - tr.history.values, q, np.arange(len(q)), wait, 0, True)

    def gates(state):
        f, s, _, _, _, _, m, _ = state
        cond = s < np.median(ref[~wait])
        return {
            "main": None,
            "vote": track(f, m, med)[:, 1] == 0,
            "core": cond,
            "both": cond & (m < np.median(med)),
            "original": np.ones(len(s), bool),
            "history": f.history.values < np.median(tr.history),
        }

    train_gates = gates(left)
    test_gates = gates(right)
    cache = {}
    base = allocate(ref, score, 20, "dp")
    yield -1, "base", score, base
    for drop in [-1, *DEV]:
        mask = q != drop
        model = solve(x, h, q, group, ok & mask, 1, True)
        cidx = 0 if drop in (-1, p) else 1 + list(np.unique(q)).index(drop)
        curve = curves[cidx : cidx + 1]
        samples = predict(x, curve)[0][wait & mask]
        value = np.zeros(43)
        value[1] = samples.mean()
        for r in range(2, 43):
            value[r] = np.maximum(samples, value[r - 1]).mean()
        threshold = np.median(med[mask])
        for key in train_gates.keys() if drop == -1 else ["main"]:
            candidate = raw(left, model, curve, value, threshold, train_gates[key])
            s = raw(right, model, curve, value, threshold, test_gates[key])
            ident = candidate.tobytes()
            if ident not in cache:
                state, lookup = prices(tr, candidate, {"ref_reserve": ref})
                price = candidate
                for _ in range(3):
                    tab = table(tr, ref, price)
                    price = adjust(candidate, state, lookup, tab)
                cache[ident] = price, tab
            price, tab = cache[ident]
            state, lookup = prices(te, s, {"ref_reserve": ref})
            test = adjust(s, state, lookup, tab)
            yield drop, key, test, allocate(price, test, 20, "dp")


def main():
    d = dataset()
    rows = []
    frames = []
    for p in DEV:
        g = d.loc[d.person == p]
        y = g.y.to_numpy()
        for drop, key, s, act in fold(d, p):
            if drop == -1:
                frames.append(g[["person", "idx"]].assign(method=key, score=s, alarm=act))
                if key == "base":
                    original = act
                if key != "main":
                    continue
                current = act
            i, j = np.where(y[:, None] > y[None, :])
            wins = sum((s[i] > s[j]) + 0.5 * (s[i] == s[j]))
            rows.append(
                [
                    p,
                    drop,
                    act @ y,
                    original @ y,
                    wins,
                    len(i),
                    sum(act > current),
                    (act > original) @ y,
                    (act < original) @ y,
                ]
            )
        print("Analysed fold", p, flush=True)
    df = pd.DataFrame(rows, columns="person drop hits base wins pairs swaps plus lost".split())
    for name, tab, by in [
        ("sensitivity_people.csv", df, ["person", "drop"]),
        ("ablation_decisions.csv.gz", pd.concat(frames), ["person", "idx", "method"]),
    ]:
        tab.to_csv(CACHE / name, index=False)
        saved = pd.read_csv(HERE / "results" / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(
            saved.sort_values(by).reset_index(drop=True),
            tab.sort_values(by).reset_index(drop=True),
            check_dtype=False,
            atol=1e-12,
            rtol=0,
        )
    print("Verified gate variants and all conditional deletions.")


if __name__ == "__main__":
    main()
