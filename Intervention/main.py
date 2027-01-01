"""Fit the budget controllers and replay Study B from prepared EEG and behavior."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from protocol import CACHE, DEV, dataset
from model.common import allocate
from metrics import people, metrics

ROOT = Path(__file__).resolve().parent
BUDGETS = (10, 20, 30)
KEYS = ["method", "budget", "person", "idx"]


def fold(args):
    from controller import fit_fold

    p, refit = args
    d = dataset()
    group = d.loc[d.person == p].reset_index(drop=True)
    train = (
        d.loc[d.person != p]
        .drop(columns=["lead", "total_errors"])
        .reset_index(drop=True)
    )
    test = group.drop(columns=["y", "lead", "total_errors"])
    ref, score, direct = fit_fold(train, test, p, refit)
    assert len(score) == len(group) and np.isfinite(score).all()
    rows = []
    for budget in BUDGETS:
        primary = allocate(ref, score, budget, "dp")
        for name, a in [("WanderEEG", primary), ("WanderEEG-direct", direct[budget])]:
            assert a.sum() == round(len(group) * budget / 100)
            rows.append(
                group[["person", "idx", "y", "lead", "total_errors"]].assign(
                    method=name, budget=budget, score=score, alarm=a
                )
            )
    print("Completed participant", p, flush=True)
    return pd.concat(rows, ignore_index=True)


def compare(pred):
    expected = pd.read_csv(
        ROOT / "results" / "decisions.csv", float_precision="round_trip"
    )
    expected = expected.sort_values(KEYS).reset_index(drop=True)
    got = pred.sort_values(KEYS).reset_index(drop=True)
    assert len(got) == 5472 and not got.duplicated(KEYS).any()
    for k in [*KEYS, "y", "total_errors", "alarm"]:
        np.testing.assert_array_equal(got[k], expected[k], err_msg=k)
    for k in ["lead", "score"]:
        np.testing.assert_allclose(got[k], expected[k], atol=1e-12, rtol=0, err_msg=k)
    print(
        "Matched 5,472 actions. Maximum score error",
        abs(expected.score - got.score).max(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int, default=2, help="Number of concurrent participant folds"
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Also refit the evidence head from the locked upstream references",
    )
    parser.add_argument(
        "--retrained-aux",
        action="store_true",
        help="Read newly trained Medformer auxiliary scores",
    )
    args = parser.parse_args()
    if not __debug__ or not 1 <= args.workers <= len(DEV):
        parser.error("Use normal Python without -O and 1 to 24 workers")
    if args.retrained_aux:
        os.environ["WANDEREEG_RETRAINED_AUX"] = "1"
    jobs = [(p, args.refit) for p in DEV]
    if args.workers == 1:
        folds = list(map(fold, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            folds = list(pool.map(fold, jobs))
    pred = pd.concat(folds, ignore_index=True)
    out = CACHE / ("refit" if args.refit else "replay")
    out.mkdir(exist_ok=True, parents=True)
    pred.to_csv(out / "decisions.csv", index=False)
    table = metrics(people(pred))
    table.to_csv(out / "main_results.csv", index=False)
    print(table.round(5).to_string(index=False))
    compare(pred)


if __name__ == "__main__":
    main()
