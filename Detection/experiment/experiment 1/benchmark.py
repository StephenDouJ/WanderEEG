"""Study A scores, participant bootstrap intervals and fold profiles."""

from pathlib import Path
import json, hashlib, sys
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
GR = ROOT / "results" / "groningen"


def linked_trials():
    with np.load(GR / "study_a_probe_links.npz") as src:
        a = src["trials"]
    if (
        hashlib.sha256(a.tobytes()).hexdigest()
        != "10110e90e1f97d5456598ff8be55d0a6208b0eb1c93696173ce9b901659ae269"
    ):
        raise ValueError("Study A ordering mismatch")
    return a


A = linked_trials() if (GR / "study_a_probe_links.npz").exists() else None
MODELS = [
    "EEGNet",
    "Hosseini",
    "Jin",
    "Groot",
    "Chen",
    "Polychroni",
    "META",
    "Kam",
    "Tang",
    "ROAMM",
    "Base",
    "WanderEEG",
]


def data():
    names = loadmat(ROOT / "upstream/MW_EEG_CNN/code_matlab/pars_stfeats.mat", simplify_cells=True)[
        "chans"
    ].tolist()
    X = np.empty((len(A), 32, 360), dtype=np.float32)
    pos = 0
    for path in sorted((GR / "epochs_2019").glob("*.npz")):
        with np.load(path) as f:
            j = pos + len(f["y"])
            assert np.array_equal(f["sample"], A[pos:j, 7]) and np.array_equal(f["y"], A[pos:j, 8]), path
            X[pos:j] = f["eeg"]
            pos = j
    assert pos == len(A) == 5145 and np.isfinite(X).all()
    return X, A.copy(), names


def save(name, score, kind, cfg):
    v = np.asarray(score, dtype=float).ravel()
    assert name in MODELS and kind in ("prob", "margin") and v.shape == (len(A),) and np.isfinite(v).all()
    assert kind == "margin" or (v.min() >= 0 and v.max() <= 1)
    groups = np.unique(A[:, [0, 9]], axis=0)
    if len(groups) != len(np.unique(groups[:, 0])):
        raise ValueError("A participant appears in multiple test folds")
    folds, counts = np.unique(groups[:, 1], return_counts=True)
    cfg = dict(
        cfg, model=name, scale=kind, rows=len(v), row_sha256=hashlib.sha256(A.tobytes()).hexdigest(),
        evaluation=dict(split="participant", folds=len(folds), test_participants_per_fold=counts.tolist()),
    )
    (OUT / f"{name}.json").write_text(
        json.dumps(
            cfg,
            ensure_ascii=False,
            indent=2,
            default=lambda x: (
                x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)
            ),
            allow_nan=False,
        ),
        encoding="utf8",
    )
    np.savez_compressed(OUT / f"{name}.npz", score=v, kind=kind)
    print(name, kind, "saved", len(v), "AUC", roc_auc_score(A[:, 8], v), flush=True)


def fit_bandpower_forest():
    # Source: Glass Brain Lab (2025), MIT, see upstream/ROAMM/LICENSE.
    import ast
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from threadpoolctl import threadpool_limits

    sys.path.insert(0, str(ROOT / "model"))
    import spectral as prep

    script = ROOT / "upstream/ROAMM/scripts/train_mw_icml.py"
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    if digest.lower() != "84b2c99555778a1c38d42d851b8ecea2861b03f20dd1065643185501103cc646":
        raise ValueError("Unexpected version of train_mw_icml.py")
    expr = {
        q.targets[0].id: q.value
        for q in ast.walk(ast.parse(script.read_text(encoding="utf8")))
        if isinstance(q, ast.Assign) and isinstance(q.targets[0], ast.Name)
    }

    def evaluate(node, env):
        return eval(compile(ast.Expression(node), str(script), "eval"), {"__builtins__": {}}, env)

    d = expr["base_models"]
    rf = evaluate(
        next(v for k, v in zip(d.keys, d.values) if k.value == "random_forest"),
        dict(RandomForestClassifier=RandomForestClassifier),
    )
    rf.set_params(n_jobs=3)
    X, a, _ = data()
    with threadpool_limits(limits=1):
        power = prep.spectral_power(X.transpose(0, 2, 1))
        assert power.shape == (len(A), 256) and np.isfinite(power).all()
        score = np.zeros(len(A))
        hist = []
        for fold in range(5):
            va = A[:, 9] == fold
            tr = ~va
            pipe = evaluate(
                expr["pipe"],
                dict(
                    Pipeline=Pipeline,
                    PCA=PCA,
                    StandardScaler=StandardScaler,
                    clf=clone(rf),
                    pca_variance=ast.literal_eval(expr["pca_variance"]),
                ),
            )
            # Within-subject undersampling follows Sun et al., §4.1.
            from imblearn.under_sampling import RandomUnderSampler

            kept = []
            for sid in np.unique(A[tr, 0]):
                rows = np.flatnonzero(tr & (A[:, 0] == sid))
                lab = A[rows, 8]
                if np.unique(lab).size < 2:
                    continue
                xsel, ysel = RandomUnderSampler(random_state=42).fit_resample(rows[:, None], lab)
                assert np.sum(ysel) * 2 == len(ysel)
                kept.append(xsel[:, 0])
            fit_idx = np.concatenate(kept)
            assert tr[fit_idx].all()
            pipe.fit(power[fit_idx], A[fit_idx, 8])
            score[va] = pipe.predict_proba(power[va])[:, 1]
            hist.append(
                dict(
                    fold=fold,
                    used=len(fit_idx),
                    classes=np.bincount(A[fit_idx, 8]),
                    n_train=int(tr.sum()),
                    n_test=int(va.sum()),
                    pca=pipe["pca"].n_components_,
                )
            )
            print(hist[-1], flush=True)
    save(
        "ROAMM",
        score,
        "prob",
        dict(
            source="https://github.com/GlassBrainLab/ROAMM/blob/77702115a8ff31f659363619b1baf2d9dae1a533/scripts/train_mw_icml.py",
            sha256=digest,
            training_balance="Within-participant undersampling for training participants with both labels (seed 42)",
            feature="Multitaper band power, 32 channels",
            bands=prep.BANDS,
            prefilter_hz=[0.5, 40],
            classifier=rf.get_params(),
            pca_threshold=pipe["pca"].n_components,
            dimensions=hist,
        ),
    )


KEYS = ["Accuracy", "BA", "AUROC", "Precision", "Recall", "F1"]


def metric(tp, tn, fp, fn, auc):
    def ratio(x, y):
        return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y != 0)

    return np.stack(
        [
            ratio(tp + tn, tp + tn + fp + fn),
            np.where((tp + fn) * (tn + fp) == 0, np.nan, (ratio(tp, tp + fn) + ratio(tn, tn + fp)) / 2),
            auc,
            np.where(tp + fp == 0, np.nan, ratio(tp, tp + fp)),
            np.where(tp + fn == 0, np.nan, ratio(tp, tp + fn)),
            np.where(2 * tp + fp + fn == 0, np.nan, ratio(2 * tp, 2 * tp + fp + fn)),
        ],
        axis=-1,
    )


def counts(y, p):
    return np.array([np.sum(y & p), np.sum(~y & ~p), np.sum(~y & p), np.sum(y & ~p)], dtype="int64")


def resample(scores, pred, w):
    subj, y = A[:, 0], A[:, 8].astype(bool)
    ids = np.unique(subj)
    boxes = np.stack([counts(y[subj == s], pred[subj == s]) for s in ids])
    pos = [scores[(subj == s) & y] for s in ids]
    neg = [np.sort(scores[(subj == s) & ~y]) for s in ids]
    pairs = np.array(
        [
            [(np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")).sum() * 0.5 for n in neg]
            for p in pos
        ]
    )
    tp, tn, fp, fn = (w @ boxes).T
    au = ((w @ pairs) * w).sum(1) / ((tp + fn) * (tn + fp))
    return metric(tp, tn, fp, fn, au)


def archives(name):
    p = ROOT / "results/predictions.csv"
    with p.open(encoding="utf8") as f:
        header = f.readline().strip().split(",")
    assert header == MODELS
    k = header.index(name)
    return np.loadtxt(p, delimiter=",", skiprows=1, usecols=k), SCALES[k], p


SCALES = [
    "prob",
    "prob",
    "margin",
    "margin",
    "prob",
    "margin",
    "prob",
    "prob",
    "prob",
    "prob",
    "prob",
    "prob",
]


def retrain_base():
    sys.path.insert(0, str(ROOT / "model"))
    import backbone as b

    methods = {"spatial_temporal": "EEGNet", "temporal_pool": "Hosseini", "channel_wavelet": "META"}
    epochs = 200
    for method, label in methods.items():
        x, y, people, group = b.load(2019)
        pred, _ = b.predictions(method, x, y, people, group, epochs, b.split(b.SEED))
        save(label, pred, "prob", dict(encoder_epochs=epochs, split_seed=b.SEED))


def aggregate():
    import pandas as pd
    from threadpoolctl import threadpool_limits

    w = np.random.default_rng(36).multinomial(30, np.ones(30) / 30, 10000)
    y = A[:, 8].astype(bool)
    rows = []
    sources = []
    boots = []
    scores = []
    kinds = []
    point = []
    for name in MODELS:
        v, kind, source = archives(name)
        scores.append(v)
        kinds.append(kind)
        pred = v > (0.5 if kind == "prob" else 0.0)
        assert np.isfinite(v).all() and v.shape == y.shape and kind in ("prob", "margin")
        sources.append(
            dict(
                model=name,
                path=str(source.relative_to(ROOT)),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                scale=kind,
                cut=0.5 if kind == "prob" else 0.0,
            )
        )
        for group, col in [("pooled", None), ("fold", 9), ("participant", 0), ("task", 2)]:
            for j in [0] if col is None else np.unique(A[:, col]):
                ix = np.ones(len(A), bool) if col is None else A[:, col] == j
                c = counts(y[ix], pred[ix])
                auc = roc_auc_score(y[ix], v[ix]) if y[ix].min() != y[ix].max() else np.nan
                m = metric(*c, auc)
                rows.append(
                    dict(
                        model=name,
                        group=group,
                        level=int(j),
                        N=ix.sum(),
                        **dict(zip(KEYS, m)),
                        **dict(zip(["TP", "TN", "FP", "FN"], c)),
                        mean_score=v[ix].mean(),
                        prevalence=y[ix].mean(),
                    )
                )
                if col is None:
                    point.append(m)
        with threadpool_limits(limits=1):
            b = resample(v, pred, np.vstack([np.ones(30, dtype=int), w]))
        np.testing.assert_allclose(b[0], point[-1], atol=1e-12)
        boots.append(b[1:])
    np.savez_compressed(
        OUT / "scores.npz", models=MODELS, kinds=kinds, scores=np.stack(scores, axis=1), trials=A
    )

    def csv(d, file):
        pd.DataFrame(d).to_csv(OUT / file, index=False, float_format="%.10g", encoding="utf-8-sig", lineterminator="\n")

    csv(sources, "sources.csv")
    all_df = pd.DataFrame(rows)
    for group in ["fold", "participant", "task", "pooled"]:
        csv(all_df[all_df.group == group], group + ".csv")
    stats = []
    for model, p, b in zip(MODELS, point, boots):
        for comparison, px, bx in [("estimate", p, b), ("WanderEEG minus method", point[-1] - p, boots[-1] - b)]:
            lo, hi = np.quantile(bx, [0.025, 0.975], axis=0)
            for j, key in enumerate(KEYS):
                stats.append(
                    dict(
                        model=model, comparison=comparison, metric=key, estimate=px[j], low=lo[j], high=hi[j]
                    )
                )
    csv(stats, "paired_intervals.csv")
    tab = ["| Method | " + " | ".join(KEYS) + " |", "|:---|" + "---:|" * 6]
    for name, p in zip(MODELS, point):
        tab.append(
            "| " + name + " | " + " | ".join(f"{x*100:.3f}" if np.isfinite(x) else "—" for x in p) + " |"
        )
    doc = (
        "# Study A · held-out windows\n\n"
        + "\n".join(tab)
        + "\n\nValues are percentages. A dash denotes undefined precision.\n"
    )
    (OUT / "table1.md").write_text(doc, encoding="utf8")
    print("\n".join(tab))
    profiles()


def profiles():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import pandas as pd

    df = pd.read_csv(OUT / "fold.csv")
    full = pd.read_csv(OUT / "pooled.csv").set_index("model").loc[MODELS]
    auc = df.pivot(index="model", columns="level", values="AUROC").loc[MODELS].to_numpy() * 100
    pair = ((df.TP + df.FN) * (df.FP + df.TN)).to_numpy().reshape(len(MODELS), 5)
    in_fold = (auc * pair).sum(1) / pair.sum(1)
    pred = (full.TP + full.FP) / full.N * 100
    total = full.AUROC.to_numpy() * 100
    data = np.column_stack([auc, in_fold, total])
    summary = pd.DataFrame(
        data, columns=["fold1", "fold2", "fold3", "fold4", "fold5", "same_fold", "pooled"], index=MODELS
    )
    summary["positive_calls_percent"] = pred
    summary.to_csv(OUT / "fold_profile.csv", index_label="model", encoding="utf-8-sig", float_format="%.8g", lineterminator="\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 9})
    ink, slate, rust, teal = "#163349", "#4C6675", "#B65F2F", "#00766D"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 5.55), gridspec_kw={"width_ratios": [7, 2.65]})
    pal = LinearSegmentedColormap.from_list("auc", [("#EFC2A9"), ("#F9FAFA"), ("#80C7BC")])
    ax.imshow(data, cmap=pal, vmin=30, vmax=70, aspect="auto")
    ax.set_yticks(
        range(len(data)),
        [
            "EEGNet",
            "Hosseini CNN",
            "Jin 2019",
            "Groot 2021",
            "Chen 2022",
            "Polychroni",
            "META",
            "Kam 2025",
            "Tang 2025",
            "ROAMM",
            "Base",
            "WanderEEG",
        ],
    )
    ax.set_xticks(range(7), ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "Within", "Pooled"])
    for i, row in enumerate(data):
        for j, x in enumerate(row):
            ax.text(
                j,
                i,
                f"{x:.1f}",
                ha="center",
                va="center",
                color=ink,
                weight="bold" if i == 11 or j == 6 else "normal",
            )
    for j in [4.5, 5.5]:
        ax.axvline(j, lw=2, color="white")
    bx.set(yticks=[], xlim=(0, max(80, pred.max() + 13)), ylim=ax.get_ylim())
    bx.set_xticks([0, 20, 40, 60])
    bx.axvline(full.prevalence.iloc[0] * 100, color=rust, ls="--", lw=1.4, zorder=0)
    bx.barh(range(len(data)), pred, color=[slate] * 10 + [teal] * 2, height=0.48)
    for i, p in enumerate(pred):
        bx.text(p + 1.6, i, f"{p:.1f}", va="center", color=ink)
    for axis, lab in [(ax, "A   AUROC by held-out group (%)"), (bx, "B   Positive calls (%)")]:
        axis.set_title(lab, loc="left", fontweight="bold", color=ink, pad=12, fontsize=11)
        axis.xaxis.tick_top()
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=5, colors=ink)
        axis.axhline(9.5, color=ink, lw=1)
    fig.subplots_adjust(left=0.14, bottom=0.145, right=0.98, wspace=0.055, top=0.86)
    fig.text(
        0.035,
        0.067,
        "Within restricts positive–negative pairs to a common fold. Pooled also compares scores generated by different folds.",
        color=slate,
    )
    fig.text(
        0.035,
        0.024,
        f"Dashed line: observed proportion of mind-wandering windows ({full.prevalence.iloc[0]:.1%}).",
        color=slate,
    )
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / ("fold_profile." + suffix), dpi=260, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    commands = {
        "aggregate": aggregate,
        "profiles": profiles,
        "roamm": fit_bandpower_forest,
        "retrain_base": retrain_base,
    }
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=commands)
    cmd = cli.parse_args().command
    if cmd != "profiles" and A is None:
        cli.error("Run tools/prepare.py first.")
    commands[cmd]()
