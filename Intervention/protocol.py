from pathlib import Path
import pandas as pd, numpy as np

HERE = Path(__file__).resolve().parent
import os

DETECTION = HERE.parent / "Detection"
DATA = Path(os.getenv("WANDEREEG_DATA", DETECTION / "data/groningen")) / "dataset_2020/beh"
CACHE = Path(os.getenv("WANDEREEG_CACHE", HERE / "work")).resolve()

DEV = [p for p in range(301, 331) if p % 5]


def participant(p):
    data = pd.read_csv(DATA / f"beh_{p}_sart.csv")
    with np.load(CACHE / f"{p}.npz") as z:
        scores = z["axes"].mean(1)
        secs = z["t"]
    ng = data.trigger.values == 33
    bad = data["resp.corr"].values == 0
    rt = data["resp.rt"].values.copy()
    rt[ng | bad] = np.nan
    block = data["blocks.thisN"].values
    assert np.all(ng.reshape(-1, 9).sum(1) == 1)
    out = []
    for j in range(9, len(data), 9):
        if block[j - 1] != block[j]:
            continue
        assert block[j] == block[j + 8] == block[j - 9]
        # Only past observations up to and including the trial at index j-1.
        prev = rt[max(j - 54, 0) : j]
        base = np.nanmedian(prev) if np.isfinite(prev).any() else 0.4
        a = np.where(np.isfinite(rt[j - 9 : j]), rt[j - 9 : j], base)
        e = scores[j - 9 : j]
        z = scores[max(0, j - 54) : j]
        row = dict(
            person=p,
            idx=j,
            go_mean=a.mean(),
            go_var=a.std(),
            go_diff=a[-3:].mean() - a[:3].mean(),
            go_dev=a.mean() - base,
            miss=np.sum((~ng & bad)[j - 9 : j]),
            last_err=bad[j - 9 : j][ng[j - 9 : j]][0] * 1.0,
            history=(np.sum((ng & bad)[:j]) + 1) / (j // 9 + 3),
            recent=e[-3:].mean(),
            level=e.mean(),
            shift=e.mean() - z.mean(),
            slope=e[-3:].mean() - e[:3].mean(),
            variation=e.std(),
        )
        # Outcome and latency for evaluation only.
        target = j + np.flatnonzero(ng[j : j + 9])[0]
        row.update(
            y=int(bad[target]),
            lead=secs[target] - secs[j - 1] - 2.1,
            total_errors=int(sum(ng & bad)),
        )
        out.append(row)
    assert len(out) == len(data) // 9 - 12 and min(r["lead"] for r in out) > 0
    return out


def dataset():
    # Preserve the original CSV round trip without persisting labels.
    from io import StringIO

    table = pd.DataFrame([r for p in DEV for r in participant(p)])
    d = pd.read_csv(StringIO(table.to_csv(index=False)))
    assert set(d.person) == set(DEV) and len(d) == 912 and d.notna().all().all()
    return d
