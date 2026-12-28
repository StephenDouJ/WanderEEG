from pathlib import Path
import os, sys, subprocess

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.setdefault("CUDNN_CONV_WSCAP_DBG", "256")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from protocol import DATA, CACHE, dataset
from model.common import runs, allocate
from metrics import metrics, people


def logistic(tr, te, cols):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.05, max_iter=300, random_state=36)
    )
    model.fit(tr[cols], tr.y)
    return model.predict_proba(tr[cols])[:, 1], model.predict_proba(te[cols])[:, 1]


def score(g):
    p = int(g.person.iloc[0])
    x = pd.read_csv(DATA / f"beh_{p}_sart.csv", usecols=["trigger", "resp.corr", "resp.rt"])
    r = x["resp.rt"].values
    good = x.trigger.eq(44).values & x["resp.corr"].eq(1).values & np.isfinite(r) & (r >= 0.2)
    out = []
    for j in g.idx:
        past = r[:j][good[:j]]
        if not good[j - 3 : j].all() or len(past) < 4 or past.std() < 1.0e-10:
            out.append(0.0)
        else:
            out.append((past.mean() - r[j - 3 : j].mean()) / past.std(ddof=1))
    return np.array(out)


METHODS = ["Medformer", "ROAMM-RF", "EEG-Deformer", "TLS-GRU", "TimesNet"]
VIEWS = [22, 534, 538, 558, 568]


def evaluate(d, name, width):
    frames = []
    if name == "Fast RT (3)":
        rates = np.concatenate([score(g) for _, g in d.groupby("person", sort=False)])
    for p, g in d.groupby("person"):
        if name == "Go run":
            tr = d[d.person != p]
            ref, s = logistic(
                pd.DataFrame(dict(run=runs(tr), y=tr.y.values)),
                pd.DataFrame(dict(run=runs(g))),
                ["run"],
            )
        elif name == "Fast RT (3)":
            ref, s = rates[d.person != p], rates[d.person == p]
        else:
            with np.load(CACHE / "runs" / str(width) / name / f"{p}.npz") as z:
                np.testing.assert_array_equal(g.idx, z["idx"])
                ref = z["ref"]
                s = z["score"]
        for b in (10, 20, 30):
            frames.append(
                g[["person", "idx", "y", "lead", "total_errors"]].assign(
                    method=name + (f" ({width})" if width else ""),
                    score=s,
                    alarm=allocate(ref, s, b, "dp"),
                    budget=b,
                )
            )
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS + ["all", "behavior", "GRU-CE"], default="all")
    parser.add_argument("--width", type=int, choices=VIEWS)
    args = parser.parse_args()
    if args.method == "GRU-CE":
        args.width = 22
    d = dataset()
    records = []
    if args.method in ["behavior", "all"]:
        records = [evaluate(d, name, None) for name in ("Go run", "Fast RT (3)")]
    for method in ["GRU-CE"] if args.method == "GRU-CE" else METHODS:
        if args.method not in ("all", method):
            continue
        for dim in [args.width] if args.width else VIEWS:
            subprocess.run(
                [sys.executable, "-B", str(P / "train.py"), method, str(dim)], check=True
            )
            records.append(evaluate(d, method, dim))
    tab = metrics(people(pd.concat(records, ignore_index=True)))
    print(tab.query("budget==20").round(3).to_string(index=False))
    tab.to_csv(CACHE / f"bench_{args.method}_{args.width or 'all'}.csv", index=False)
