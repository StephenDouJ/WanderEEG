"""Rebuild the development tables from released traces without fitting the policy."""

from pathlib import Path
import numpy as np
import pandas as pd

from metrics import metrics, paired, people
from protocol import CACHE, DEV


RESULTS = Path(__file__).resolve().parent / "results"
POLICIES = ("WanderEEG", "WanderEEG-direct")
KEYS = ["person", "idx", "budget"]
LABELS = ["y", "lead", "total_errors"]
BUDGETS = [10, 20, 30]
VARIANTS = {
    "Anchor", "Anchor reranked", "Two-sided", "Delay only",
    "Advance cap", "Original ranking",
}


def read(name):
    return pd.read_csv(RESULTS / name, float_precision="round_trip")


def check_windows(frame, methods):
    assert set(frame.method) == set(methods)
    assert not frame.duplicated(["method", *KEYS]).any()
    assert len(frame) == 2736 * len(methods)
    assert set(frame.person) == set(DEV) and set(frame.budget) == set(BUDGETS)
    assert frame.alarm.isin([0, 1]).all() and frame.y.isin([0, 1]).all()
    assert np.isfinite(frame[["alarm", "score", *LABELS]].to_numpy()).all()
    assert frame.lead.min() > 0
    order = ["method", "budget", "person", "idx"]
    per = people(frame.sort_values(order))
    assert len(per) == len(methods) * len(DEV) * len(BUDGETS)
    np.testing.assert_array_equal(per.alerts, np.rint(per.n * per.budget / 100))
    return per


def policy_intervals(per):
    """Use identical participant draws for each policy versus the same comparators."""
    pieces = []
    external = ~per.method.isin(POLICIES)
    for policy in POLICIES:
        selected = per[external | per.method.eq(policy)].copy()
        selected.loc[selected.method == policy, "method"] = "WanderEEG"
        pieces.append(paired(selected).assign(policy=policy))
    return pd.concat(pieces, ignore_index=True)


def control_summary(per, ref):
    """Secondary controls retain only sufficient statistics for pooled comparisons."""
    fields = ["method", "budget", "person", "n", "events", "all_errors",
              "alerts", "hits", "seconds", "wins", "pairs"]
    assert not set(ref.method).intersection(POLICIES)
    assert ref.method.nunique() == 12
    folds = pd.concat([ref[fields], per[fields]], ignore_index=True)
    assert not folds.duplicated(fields[:3]).any()
    assert set(folds.person) == set(DEV) and set(folds.budget) == set(BUDGETS)
    assert len(folds) == 14 * 3 * 24
    assert folds.groupby(["budget", "person"])[["n", "events", "all_errors", "pairs"]].nunique().max().max() == 1
    np.testing.assert_allclose(folds.alerts, np.rint(folds.n * folds.budget / 100), rtol=0, atol=1e-10)
    totals = folds.groupby(fields[:2])[fields[3:]].sum().reset_index()
    totals["precision"] = 100 * totals.hits / totals.alerts
    totals["recall"] = 100 * totals.hits / totals.events
    totals["full_recall"] = 100 * totals.hits / totals.all_errors
    totals["auc"] = 100 * totals.wins / totals.pairs
    totals["lead_sec"] = totals.seconds / totals.hits
    totals["false_alerts"] = totals.alerts - totals.hits

    # The control archives have no fold AP or late-prompt counts. Calculate
    # only the three paired contrasts supported by the stored counts.
    draws = np.random.default_rng(36).integers(0, 24, (10000, 24))
    sampled = {}
    for name, g in folds[folds.budget == 20].groupby("method"):
        x = g.sort_values("person")[["hits", "alerts", "events", "wins", "pairs"]].to_numpy()
        h, a, e, w, p = x[draws].sum(axis=1).T
        sampled[name] = (x[:, 0], 100 * np.c_[h / a, h / e, w / p])
    rows = []
    at20 = totals[totals.budget == 20].set_index("method")
    for policy in POLICIES:
        h, x = sampled[policy]
        for name in sorted(ref.method.unique()):
            g, y = sampled[name]
            lo, hi = np.percentile(x - y, [2.5, 97.5], axis=0)
            for j, key in enumerate(["precision", "recall", "auc"]):
                rows.append(dict(policy=policy, method=name, metric=key,
                                 delta=at20.at[policy, key] - at20.at[name, key],
                                 lo=lo[j], hi=hi[j], win=sum(h > g), tie=sum(h == g),
                                 loss=sum(h < g)))
    return totals, pd.DataFrame(rows)


def tables():
    d = read("decisions.csv")
    per = check_windows(d, POLICIES)
    assert d.groupby(["person", "idx"])[LABELS + ["score"]].nunique().max().max() == 1
    assert d.groupby(KEYS).ngroups == 2736
    labels = d[d.method == POLICIES[0]][KEYS + LABELS]
    assert labels.groupby(["person", "idx"]).size().eq(3).all()
    assert labels.groupby("person").total_errors.nunique().eq(1).all()
    assert d[d.budget == 20].groupby(KEYS).alarm.nunique().eq(1).all()
    comparisons = read("baseline_decisions.csv.gz").merge(
        labels, on=KEYS, how="left", validate="many_to_one"
    )
    methods = {"Go run", "Fast RT (3)"} | {
        f"{name} ({width})" for name in ("Medformer", "ROAMM-RF", "EEG-Deformer", "TLS-GRU", "TimesNet")
        for width in (22, 534, 538, 558, 568)
    }
    opponents = check_windows(comparisons, methods)
    combined = pd.concat([per, opponents], ignore_index=True)
    variants = read("ablation_decisions.csv.gz").merge(
        labels, on=KEYS, how="left", validate="many_to_one"
    )
    variant_per = check_windows(variants, {f"{v} / {r}" for v in VARIANTS for r in ("allocator", "direct")})
    controls, control_ci = control_summary(per, read("control_folds.csv"))
    return {
        "main_results.csv": metrics(per),
        "per_subject.csv": per,
        "baseline_comparison.csv": metrics(combined),
        "confidence_intervals.csv": policy_intervals(combined),
        "reference_controls.csv": controls,
        "control_intervals.csv": control_ci,
        "ablation.csv": metrics(variant_per),
    }


if __name__ == "__main__":
    out = CACHE / "supplement"
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in tables().items():
        frame.to_csv(out / name, index=False)
        print(out / name, len(frame), "rows")
