"""Reproduce the frozen development experiment from prepared EEG and behavior."""

from pathlib import Path
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import numpy as np
import pandas as pd
from protocol import dataset, DEV, CACHE
from model import policy
from model.common import allocate, weights
from metrics import people, metrics

RESULTS = Path(__file__).resolve().parent / "results"


def run(d, refit=False):
    predictions = []
    for p in DEV:
        g = d[d.person == p]
        test = g.drop(columns=["y", "lead", "total_errors"])
        w = weights(p, "policy")
        if refit:
            from model.fit import fit

            w = fit(d.loc[d.person != p], p)
        scores = policy.replay(test, p, w)
        assert len(scores) == len(g) and np.isfinite(scores).all()
        for b in (10, 20, 30):
            actions = allocate(w["ref"], scores, b, "dp")
            predictions.append(
                g[["person", "idx", "y", "lead", "total_errors"]].assign(
                    method="WanderEEG", budget=b, score=scores, alarm=actions
                )
            )
        print("Replayed fold", p, flush=True)
    return pd.concat(predictions, ignore_index=True)


def compare(pred):
    ref = pd.read_csv(RESULTS / "decisions.csv", float_precision="round_trip")
    keys = ["person", "idx", "budget"]
    ref = ref.sort_values(keys).reset_index(drop=True)
    got = pred.sort_values(keys).reset_index(drop=True)
    assert len(got) == 2736 and not got.duplicated(keys).any()
    for k in [*keys, "method", "y", "total_errors", "alarm"]:
        np.testing.assert_array_equal(got[k], ref[k])
    for k in ("score", "lead"):
        np.testing.assert_allclose(got[k], ref[k], atol=1e-12, rtol=0)
    print("Matched 2,736 actions. Max absolute score error", abs(ref.score - got.score).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Refit the final policy within each training fold, keeping its input models fixed",
    )
    parser.add_argument(
        "--retrained-aux",
        action="store_true",
        help="Use the freshly trained out-of-fold Medformer (558) scores at test time",
    )
    args = parser.parse_args()
    if args.retrained_aux:
        os.environ["WANDEREEG_RETRAINED_AUX"] = "1"
    out = CACHE / ("refit" if args.refit else "replay")
    out.mkdir(exist_ok=True, parents=True)
    predictions = run(dataset(), args.refit)
    predictions.to_csv(out / "decisions.csv", index=False)
    table = metrics(people(predictions))
    table.to_csv(out / "main_results.csv", index=False)
    print(table.round(4).to_string(index=False))
    compare(predictions)
