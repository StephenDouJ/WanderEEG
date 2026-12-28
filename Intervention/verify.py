"""Offline integrity, replay metrics, reference tables and participant-paired CIs."""

import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from metrics import people, metrics, paired
from protocol import DEV

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(name):
    return pd.read_csv(RESULTS / name, float_precision="round_trip")


def check(frame, name, by):
    saved = read(name).sort_values(by).reset_index(drop=True)
    frame = frame.sort_values(by).reset_index(drop=True)
    assert not saved.duplicated(by).any() and len(saved) == len(frame)
    pd.testing.assert_frame_equal(
        saved, frame[saved.columns], check_dtype=False, check_exact=False, atol=1.0e-9, rtol=0
    )


def verify():
    if not __debug__:
        raise RuntimeError("Use normal Python without -O")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        with (ROOT / path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(path)
    d = read("decisions.csv")
    keys = ["person", "idx", "budget"]
    assert set(d.person) == set(DEV) and not d.duplicated(keys).any() and len(d) == 2736
    np.testing.assert_array_equal(d.groupby("budget").alarm.sum(), [88, 176, 280])
    assert (
        d.groupby(["person", "idx"])[["y", "score", "lead", "total_errors"]].nunique().max().max()
        == 1
    )
    assert d.lead.min() > 0
    labels = d[keys + ["y", "lead", "total_errors"]]
    ext = read("baseline_decisions.csv.gz")
    assert not ext.duplicated(["method"] + keys).any() and len(ext) == 27 * len(d)
    allrows = pd.concat([d, ext.merge(labels, on=keys, validate="many_to_one", how="left")])
    assert allrows.notna().all().all() and allrows.alarm.isin([0, 1]).all()
    per = people(allrows)
    assert len(per) == 28 * 24 * 3
    np.testing.assert_array_equal(per.alerts, np.rint(per.n * per.budget / 100))
    check(per.query('method=="WanderEEG"'), "per_subject.csv", ["person", "budget"])
    base = metrics(per)
    check(base, "baseline_comparison.csv", ["method", "budget"])
    check(paired(per), "confidence_intervals.csv", ["method", "metric"])
    main = base.query('method=="WanderEEG"')
    check(main, "main_results.csv", ["method", "budget"])
    np.testing.assert_array_equal(main.hits, [51, 111, 138])
    ab = read("ablation_decisions.csv.gz").merge(
        labels.query("budget==20"), on=["person", "idx"], validate="many_to_one"
    )
    assert len(ab) == 7 * 912
    counts = people(ab)
    abref = read("ablation.csv")
    fields = ["method", "person", "hits", "useful", "wins", "pairs"]

    def aligned(a):
        return a[fields].sort_values(fields[:2]).reset_index(drop=True)

    pd.testing.assert_frame_equal(aligned(counts), aligned(abref), check_dtype=False)
    sens = read("sensitivity_people.csv").groupby("drop").sum().drop(columns="person").reset_index()
    sens["auc"] = 100 * sens.wins / sens.pairs
    sens["improves"] = (sens.hits > sens.base) & (sens.wins > 4690)
    check(sens, "sensitivity.csv", ["drop"])
    print(
        main[
            [
                "budget",
                "alerts",
                "hits",
                "precision",
                "recall",
                "within_auc",
                "accuracy",
                "ba",
                "lead_sec",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        "Verified 24 folds, three quotas, 27 comparator configurations, paired intervals, ablation counts and deletion summaries."
    )


if __name__ == "__main__":
    verify()
