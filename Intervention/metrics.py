"""Pooled operating points and within-person discrimination."""

import pandas as pd
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def people(x):
    rows = []
    for (label, b, p), g in x.groupby(["method", "budget", "person"]):
        y = g.y.values
        pos = y.sum()
        n = len(g)
        a = g.alarm.values
        pairs = pos * (n - pos)
        wins = rankdata(g.score)[y == 1].sum() - pos * (pos + 1) / 2
        rows.append(
            dict(
                method=label,
                budget=b,
                person=p,
                n=n,
                events=pos,
                all_errors=g.total_errors.iloc[0],
                alerts=a.sum(),
                hits=a @ y,
                seconds=(a * y) @ g.lead.values,
                wins=wins,
                pairs=pairs,
                useful=(a * y) @ (g.lead.values >= 2),
                late=a[np.arange(n) / n >= 0.75].sum(),
                ap=average_precision_score(y, g.score),
                auc=wins / pairs,
            )
        )
    return pd.DataFrame(rows)


def metrics(per):
    k = ["method", "budget"]
    s = per.groupby(k).sum(numeric_only=True).drop(columns=["person"])
    assert (s.n == 912).all() and (s.events == 300).all() and (s.all_errors == 369).all()
    s["tp"] = s.hits
    s["fp"] = s.alerts - s.hits
    s["fn"] = s.events - s.hits
    s["tn"] = s.n - s.events - s.fp
    s["precision"] = 100 * s.hits / s.alerts
    s["recall"] = 100 * s.hits / s.events
    s["f1"] = 200 * s.hits / (s.events + s.alerts)
    s["accuracy"] = 100 * (s.tp + s.tn) / s.n
    s["ba"] = 0.5 * (s.recall + 100 * s.tn / (s.n - s.events))
    s["full_recall"] = 100 * s.hits / s.all_errors
    s["within_auc"] = 100 * s.wins / s.pairs
    s["macro_auc"] = 100 * per.groupby(k).auc.mean()
    s["macro_ap"] = 100 * per.groupby(k).ap.mean()
    s["lead_sec"] = s.seconds / s.hits
    return s.drop(columns=["ap", "auc", "tp"]).reset_index()


def paired(per):
    primary = per[per.budget == 20].sort_values("person")
    idx = np.random.default_rng(36).integers(0, 24, (10000, 24))

    def resample(key):
        v = primary.loc[
            primary.method == key, ["hits", "alerts", "events", "wins", "pairs"]
        ].to_numpy()
        h, a, e, w, p = v[idx].sum(1).T
        return v[:, 0], 100 * np.c_[h / a, h / e, w / p]

    out = []
    table = metrics(primary).set_index("method")
    h, x = resample("WanderEEG")
    for name in sorted(set(primary.method) - {"WanderEEG"}):
        g, y = resample(name)
        lo, hi = np.percentile(x - y, [2.5, 97.5], axis=0)
        for j, k in enumerate(["precision", "recall", "within_auc"]):
            out.append(
                dict(
                    method=name,
                    metric=k,
                    delta=table.at["WanderEEG", k] - table.at[name, k],
                    lo=lo[j],
                    hi=hi[j],
                    win=sum(h > g),
                    tie=sum(h == g),
                    loss=sum(h < g),
                )
            )
    return pd.DataFrame(out)
