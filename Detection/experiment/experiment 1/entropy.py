"""Study A adaptations of Chen et al. (2022) and Tang et al. (2025)."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import ast, hashlib, sys
import numpy as np
import pywt, sklearn
from scipy.signal import periodogram
from scipy.special import ndtr, xlogy
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.metrics import roc_auc_score
from benchmark import ROOT, data, save

BASE = dict(
    sample_hz=256,
    sklearn=sklearn.__version__,
    pywavelets=pywt.__version__,
    modality="EEG only",
    wavelet="db4, symmetric padding, 5 levels",
    n_jobs=8,
)


def entropy(p):
    s = p.sum(1, keepdims=True)
    p = p / np.where(s > 0, s, 1)
    return -xlogy(p, p).sum(1)


def patterns(z, m, full):
    """PE via ordinal comparisons, then DE and FDE (Chen eqs. 3–9). Stable ties."""

    def hist(code, k):
        rows, n = code.shape
        bins = code + np.arange(rows, dtype=np.int32)[:, None] * k
        count = np.bincount(bins.ravel(), minlength=rows * k).reshape(rows, k)
        u = np.arange(n + 1, dtype=float)
        return np.log(n) - xlogy(u, u)[count].sum(1) / n

    a, b = z[:, : z.shape[1] - m + 1], z[:, 1 : z.shape[1] - m + 2]
    pe = (a > b).astype(np.int32)
    if m == 3:
        c = z[:, 2:]
        pe = pe * 4 + 2 * (a > c) + (b > c)
    yield hist(pe, 2 if m == 2 else 8)
    if not full:
        return
    sd = z.std(1, keepdims=True)
    u = ndtr((z - z.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1))
    u = np.minimum((6 * u).astype(np.int32), 5)
    a, b = u[:, : u.shape[1] - m + 1], u[:, 1 : u.shape[1] - m + 2]
    de, fd = a * 6 + b, b - a + 5
    if m == 3:
        de = de * 6 + u[:, 2:]
        fd = fd * 11 + u[:, 2:] - b + 5
    yield hist(de, 6**m)
    yield hist(fd, 11 ** (m - 1))


def features(x, extended):
    x = np.ascontiguousarray(x, dtype=np.float64)
    waves = pywt.wavedec(x, "db4", mode="symmetric", level=5, axis=1)
    vals = {}
    lengths = {}

    def multi(z, key, m):
        # A single pattern has zero entropy.
        lengths[key] = dict(samples=z.shape[1], embedding=m, patterns={})
        for s in range(1, min(20 if extended else 10, z.shape[1] // (m + 1)) + 1):
            n = z.shape[1] // s
            w = z[:, : n * s].reshape(len(z), n, s).mean(2)
            lengths[key]["patterns"][s] = n - m + 1
            for kind, value in zip(("MPE", "MDE", "MFDE"), patterns(w, m, extended)):
                vals[f"{key}_{kind}_{s}"] = value if extended else value / np.log(2)

    multi(x, "raw", 3)
    if extended:
        dx = np.diff(x, axis=1)
        sd, sd1, sd2 = [z.std(1) for z in (x, dx, np.diff(dx, axis=1))]
        vals.update(
            mean=x.mean(1),
            power=(x * x).mean(1),
            first_diff=np.abs(dx).mean(1),
            mobility=sd1 / sd,
            complexity=sd2 * sd / sd1**2,
        )
        f, p = periodogram(x, fs=256, axis=1)
        for lo, hi in [(4, 8), (8, 13), (13, 30), (30, 40)]:
            ps = p[:, (f >= lo) & (f < hi)]
            vals[f"PSD{lo}"] = ps.mean(1)
            vals[f"SpecEnt{lo}"] = entropy(ps)
        vals["SpecEnt"] = entropy(p[:, (f >= 0.5) & (f <= 40)])
        for j, band in enumerate(("A5", "D5", "D4", "D3", "D2")):
            w = waves[j]
            multi(w, band, 2 if j < 2 else 3)
            vals[band + "_mean"] = w.mean(1)
            vals[band + "_power"] = (w * w).mean(1)
            vals[band + "_std"] = w.std(1)
            vals[band + "_RAM"] = np.abs(w).mean(1) / np.abs(waves[j + 1]).mean(1)
            vals[band + "_Ent"] = entropy(w * w)
            vals[band + "_SpecEnt"] = entropy(periodogram(w, axis=1)[1])
    else:
        for band, w in zip(("A5", "D5", "D4", "D3"), waves):
            vals[band + "_power"] = (w * w).mean(1)
    mat = np.stack(list(vals.values()), axis=1).astype(np.float32)
    if not np.isfinite(mat).all():
        raise ArithmeticError("Non-finite feature")
    return mat, list(vals), lengths


def entropy_forest(seed):
    return RF(n_estimators=700, max_depth=12, max_features="sqrt", random_state=seed, n_jobs=8)


def fit_two_channel_forest(X, a, names):
    y, fold = a[:, 8], a[:, 9]
    all_features = {}
    selected = np.array([names.index("T7"), names.index("Fp2")])
    for k in selected:
        x, labels, lengths = features(X[:, k], extended=True)
        all_features[k] = x
    hist = []
    score = np.full(len(y), np.nan)
    for f in range(5):
        tr = fold != f
        x = np.concatenate([all_features[c] for c in selected], axis=1)
        columns = [names[c] + "_" + label for c in selected for label in labels]
        valid = np.flatnonzero(np.ptp(x[tr], axis=0) > 0)
        corr = np.corrcoef(x[tr][:, valid].T)
        _, comp = connected_components(corr > 0.9, directed=False)
        keep = valid[np.unique(comp, return_index=True)[1]]
        rf = entropy_forest(36 + f).fit(x[tr][:, keep], y[tr])
        top = keep[np.argsort(-rf.feature_importances_, kind="stable")[:40]]
        rf = entropy_forest(36 + f).fit(x[tr][:, top], y[tr])
        score[~tr] = rf.predict_proba(x[~tr][:, top])[:, 1]
        hist.append(
            dict(
                fold=f,
                seed=rf.random_state,
                channels=[names[c] for c in selected],
                n_features=len(columns),
                n_variable=len(valid),
                clusters=len(keep),
                selected=[columns[j] for j in top],
                train_n=tr.sum(),
                test_n=(~tr).sum(),
            )
        )
    cfg = dict(
        BASE,
        source="https://doi.org/10.1109/JBHI.2022.3187346",
        implementation="Chen et al. (2022), EEG adaptation of Tables I–III and X–XI",
        channels=[names[k] for k in selected],
        selection="First feature per correlation cluster (r > 0.9), then top 40 by training-set impurity importance",
        rf={k: v for k, v in rf.get_params().items() if k != "random_state"},
        time="mean, power, mean absolute first difference, Hjorth mobility and complexity",
        spectral="Mean boxcar periodogram PSD in [4,8), [8,13), [13,30), [30,40) Hz; spectral entropy for each and 0.5-40 Hz.",
        wave="A5 and D5–D2 at 256 Hz, adapted from Table XI",
        entropy="MPE, MDE and MFDE in nats, up to 20 scales with at least two patterns each",
        n_features_per_channel=len(labels),
        short_window_patterns=lengths,
        folds=hist,
    )
    save("Chen", score, "prob", cfg)


class MRMR:
    """Ding–Peng mutual information difference on training data."""

    def __init__(self, k):
        self.k = k

    def fit_transform(self, x, y):
        center = x.mean(0, dtype=float)
        sd = x.std(0, dtype=float)
        z = 1 + (x > center + sd).astype(int) - (x < center - sd).astype(int)
        bins = np.column_stack([z, y]).astype(int)
        n, d = bins.shape
        onehot = np.eye(3)[bins].reshape(n, 3 * d)
        p = (onehot.T @ onehot / n).reshape(d, 3, d, 3)
        joint = -xlogy(p, p).sum((1, 3))
        h = joint.diagonal()
        mi = h[:, None] + h[None, :] - joint
        score = mi[:-1, -1].copy()
        self.selected_indices_ = []
        for _ in range(self.k):
            self.selected_indices_.append(int(np.argmax(score)))
            score = mi[:-1, -1] - mi[:-1, self.selected_indices_].mean(1)
            score[self.selected_indices_] = -np.inf
        return self.transform(x)

    def transform(self, x):
        return x[:, self.selected_indices_]


def fit_multichannel_forest(X, a, names):
    from imblearn.over_sampling import SMOTE
    from sklearn import metrics
    import imblearn

    upstream = ROOT / "upstream" / "Tang25"

    def read(name, digest):
        file = upstream / name
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
        return ast.parse(file.read_text(encoding="utf8"))

    # Preserve trial order when extracting scores from the upstream classifier.
    tree = read("lpo_cv_base.py", "b9891be55535f2b3d6e2136c74e4fe027df54610f5298c3724c8b369a238376d")
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rf_clf")
    env = dict(np=np, metrics=metrics, RandomForestClassifier=RF, SMOTE=SMOTE)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "lpo_cv_base.py", "exec"), env)
    setup = read("video_eeg_cv.py", "3ca24b8395a2ff11356cdec910d4d9b6d7b9a44714e7fbaaf4b13f605d913392")
    for n in ast.walk(setup):
        if (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in ("model", "sm")
        ):
            exec(compile(ast.Module(body=[n], type_ignores=[]), "video_eeg_cv.py", "exec"), env)
    rf = env["model"].set_params(n_jobs=8)
    sm = env["sm"]
    y, fold = a[:, 8], a[:, 9]
    parts = []
    columns = []
    for k, c in enumerate(names):
        z, labels, lengths = features(X[:, k], extended=False)
        parts.append(z)
        columns.extend([c + "_" + j for j in labels])
    order = [k * 14 + j for js in (range(10), range(10, 14)) for k in range(len(names)) for j in js]
    x = np.concatenate(parts, axis=1)[:, order]
    columns = [columns[i] for i in order]
    score = np.full(len(y), np.nan)
    hist = []

    class CV:
        def split(self, x, y):
            for f in range(5):
                self.test = np.flatnonzero(fold == f)
                yield np.flatnonzero(fold != f), self.test

    cv = CV()
    select = MRMR(120)

    class Record:
        def fit(self, x, y):
            self.feature_importances_ = rf.fit(x, y).feature_importances_
            hist.append(
                dict(
                    fold=len(hist),
                    after_smote=np.bincount(y.astype(int)),
                    selected=[columns[j] for j in select.selected_indices_],
                )
            )

        def predict_proba(self, x):
            p = rf.predict_proba(x)
            score[cv.test] = p[:, 1]
            return p

        def predict(self, x):
            return rf.predict(x)

    out = env["rf_clf"](x, y, cv, Record(), mr=select, sm=sm)
    assert np.isclose(out["Roc-auc"], roc_auc_score(y, score))
    cfg = dict(
        BASE,
        source="https://doi.org/10.3758/s13428-025-02847-4",
        repository="https://github.com/TangGe666/mind_wandering_EEG_video",
        commit="3546b3e8401e5288fa1650c32f3dc84863339014",
        implementation="Tang et al. rf_clf and SMOTE with local EEG features and mRMR",
        channels=names,
        selection="mRMR on three bins split at training mean ± SD. Fit on continuous features.",
        selected_features=select.k,
        entropy="log2, m=3, delay 1, scales 1-10, non-overlapping block means, stable ties",
        wave="Mean squared coefficients A5,D5,D4,D3 (nominal 0-4,4-8,8-16,16-32 Hz)",
        short_window_patterns=lengths,
        n_features=x.shape[1],
        smote=sm.get_params(),
        imblearn=imblearn.__version__,
        rf=rf.get_params(),
        folds=hist,
    )
    save("Tang", score, "prob", cfg)


if __name__ == "__main__":
    input_data = data()
    for model in sys.argv[1:] or ["Tang", "Chen"]:
        {"Chen": fit_two_channel_forest, "Tang": fit_multichannel_forest}[model](*input_data)
