"""Secondary comparators. Budgeted random timing is evaluated in expectation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import CACHE, HERE, dataset
from model.common import allocate
from metrics import people, metrics
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BEH = ["go_mean", "go_var", "go_diff", "go_dev", "miss", "last_err", "history"]
DYN = ["level", "recent", "shift", "slope", "variation"]


def logistic(tr, te, cols):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.05, max_iter=300, random_state=36)
    )
    model.fit(tr[cols], tr.y)
    return model.predict_proba(tr[cols])[:, 1], model.predict_proba(te[cols])[:, 1]


def scores(tr, te):
    yield "Random expectation", np.ones(len(tr)), np.zeros(len(te)), "random"
    yield "Periodic", np.ones(len(tr)), np.zeros(len(te)), "periodic"
    yield "Fixed EEG", tr.recent.values, te.recent.values, "fixed"
    yield "Behavior", *logistic(tr, te, BEH), "dp"
    yield "Static fusion", *logistic(tr, te, BEH + ["recent"]), "dp"


if __name__ == "__main__":
    d = dataset()
    frames = []
    for p, g in d.groupby("person"):
        tr = d[d.person != p].drop(columns=["lead", "total_errors"])
        te = g.drop(columns=["lead", "total_errors", "y"])
        for name, ref, s, kind in scores(tr, te):
            for budget in [10, 20, 30]:
                alarm = allocate(ref, s, budget, kind)
                frames.append(
                    g[["person", "idx", "y", "lead", "total_errors"]].assign(
                        method=name, budget=budget, score=s, alarm=alarm
                    )
                )
    table = metrics(people(pd.concat(frames, ignore_index=True)))
    table.to_csv(CACHE / "controls.csv", index=False)
    expected = pd.read_csv(HERE / "results/reference_controls.csv").rename(
        columns={"auc": "within_auc"}
    )
    check = expected.merge(table, on=["method", "budget"], suffixes=("_ref", "_new"))
    assert len(check) == 15
    for col in ["hits", "alerts", "precision", "recall", "full_recall", "within_auc", "lead_sec"]:
        np.testing.assert_allclose(check[col + "_ref"], check[col + "_new"], rtol=0, atol=1e-9)
    print("Verified all secondary rules at all three budgets.")
