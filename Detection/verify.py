"""Check file hashes and reproduce pooled metrics from the published counts."""

from pathlib import Path
from math import isfinite, isclose
import argparse
import csv
import hashlib

MARGINS = ["Jin", "Groot", "Polychroni"]
ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(path, scores):
    import numpy as np

    with np.load(path, allow_pickle=False) as computed:
        for key, column in (("probability", "WanderEEG"), ("base", "Base")):
            reference = np.array([float(row[column]) for row in scores])
            values = computed[key]
            if values.shape != reference.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid predictions for {column}")
            np.testing.assert_allclose(values, reference, atol=1e-7, rtol=0)
            if key == "probability":
                np.testing.assert_array_equal(values > 0.5, reference > 0.5)
            print(f"{column} maximum error {np.max(np.abs(values - reference)):.3g}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--computed", type=Path, help="Check a probability archive saved by main.py")
    args = cli.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed file: {name}")
    scores = read("results/predictions.csv")
    if args.computed:
        compare(args.computed, scores)
    table = read("experiment/experiment 1/pooled.csv")
    pairs = {
        r["model"]: r
        for r in read("experiment/experiment 2/pair_auc.csv")
        if r["subset"] == "all" and r["layer"] == "5"
    }
    keys = ["Accuracy", "BA", "AUROC", "Precision", "Recall", "F1"]
    if len(scores) != 5145 or list(scores[0]) != [r["model"] for r in table]:
        raise ValueError("Prediction matrix and pooled table disagree")
    print("Method         " + "".join(k.rjust(11) for k in keys))
    for r in table:
        name = r["model"]
        tp, tn, fp, fn = (int(r[k]) for k in ("TP", "TN", "FP", "FN"))
        n = tp + tn + fp + fn
        values = [float(s[name]) for s in scores]
        if not all(map(isfinite, values)) or len(values) != n:
            raise ValueError(f"Invalid scores for {name}")
        cut = 0 if name in MARGINS else 0.5
        if sum(x > cut for x in values) != tp + fp:
            raise ValueError(f"Mismatch in predicted positives for {name}")
        p = pairs[name]
        if int(p["n_pairs"]) != (tp + fn) * (tn + fp):
            raise ValueError(f"Mismatch in pair counts for {name}")
        auc = float(p["wins_half_ties"]) / int(p["n_pairs"])
        recall = tp / (tp + fn)
        metrics = [
            (tp + tn) / n,
            (recall + tn / (tn + fp)) / 2,
            auc,
            tp / (tp + fp) if tp + fp else None,
            recall,
            2 * tp / (2 * tp + fp + fn),
        ]
        for k, value in zip(keys, metrics):
            if value is None and not r[k]:
                continue
            if value is None or not isclose(value, float(r[k]), abs_tol=1e-9):
                raise ValueError(f"Metric mismatch for {name}: {k}")
        print(
            name.ljust(15) + "".join(f"{v*100:10.3f}%" if v is not None else "         NA" for v in metrics)
        )
    print("Verified distribution files, 5,145 scores per method and all pooled metrics.")


if __name__ == "__main__":
    main()
