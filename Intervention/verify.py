"""Check hashes and recompute the published Study B tables without raw data."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from supplement import POLICIES, read, tables

ROOT = Path(__file__).resolve().parent


def verify():
    if not __debug__:
        raise RuntimeError("Use normal Python without -O")
    checked = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, path = line.split("  ", 1)
        file = (ROOT / path).resolve()
        if not file.is_relative_to(ROOT) or file in checked:
            raise ValueError(path)
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(path)
        checked.add(file)

    computed = tables()
    needed = set(computed) | {
        "decisions.csv", "baseline_decisions.csv.gz", "ablation_decisions.csv.gz",
        "control_folds.csv",
    }
    assert {ROOT / "results" / name for name in needed} <= checked
    for name, got in computed.items():
        pd.testing.assert_frame_equal(
            read(name), got, check_dtype=False, check_exact=False, atol=1e-9, rtol=0,
            obj=name,
        )

    summary = computed["main_results.csv"]
    for policy, hits, timely in zip(
        POLICIES, ([62, 125, 156], [54, 125, 141]), ([57, 116, 143], [51, 116, 130])
    ):
        rows = summary[summary.method == policy].sort_values("budget")
        np.testing.assert_array_equal(rows.budget, [10, 20, 30])
        np.testing.assert_array_equal(rows.alerts, [88, 176, 280])
        np.testing.assert_array_equal(rows.hits, hits)
        np.testing.assert_array_equal(rows.useful, timely)
        assert (rows.wins == 5140).all() and (rows.pairs == 6816).all()
    print(summary[["method", "budget", "alerts", "hits", "precision", "recall",
                   "within_auc", "accuracy", "ba", "lead_sec"]].round(4).to_string(index=False))
    print("Verified 5,472 policy decisions, 27 comparators, 12 secondary controls, "
          "paired intervals and six ablations on both routes.")


if __name__ == "__main__":
    verify()
