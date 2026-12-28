"""Single-window SVM baselines for Study A."""

import os, sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import numpy as np
from scipy import ndimage, signal
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from sklearn.feature_selection import RFE
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from benchmark import ROOT, data, save

FS = 256
TIME = (np.arange(360) - 102) * 1000 / FS
MARKER_DIR = ROOT / "upstream/Jin2019/code_matlab"
GRIDS = {"Jin": ([-3, 0, 3, 6], [-12, -8, -5, -2]), "Groot": ([-1, 2, 5, 8], [-12, -8, -5, -2])}
SIZES = [4, 8, 16, 32, 64, 92]


def wavelet_peak(x, spec):
    """compute_Wst.m + local_peak.m. One extra cell on each side for regional comparisons."""

    def axis(low, high):
        t = np.arange(1.0, 3500.0, 1000 / FS)
        return t[np.argmin(abs(t - low)) - 1 : np.argmin(abs(t - high)) + 2]

    lag = axis(spec["x2searchLower"], spec["x2searchUpper"])
    scale = axis(*spec["yRng2search"])
    sign = spec["sign"]
    r2 = ((TIME - lag[:, None]) / scale[:, None, None]) ** 2
    basis = ((1 - 16 * r2) * np.exp(-8 * r2) / np.sqrt(scale[:, None, None])).reshape(-1, 360)
    del r2
    out = np.zeros((len(x), 3))
    for i in range(0, len(x), 48):
        w = sign * (x[i : i + 48] @ basis.T).reshape(-1, len(scale), len(lag))
        w[w != ndimage.maximum_filter(w, (1, 3, 3))] = -np.inf
        tile = w[:, 1:-1, 1:-1].transpose(0, 2, 1).reshape(len(w), -1)
        loc = tile.argmax(axis=1)
        val = tile[np.arange(len(w)), loc]
        l, s = np.unravel_index(loc, (len(lag) - 2, len(scale) - 2))
        out[i : i + len(w)] = np.where(
            np.isfinite(val[:, None]), np.c_[sign * val, lag[l + 1], scale[s + 1]], 0.0
        )
    return out


def erp_and_phase_features(x, names):
    from mne.channels.interpolation import _make_interpolation_matrix

    marker = loadmat(MARKER_DIR / "pars_marker.mat", simplify_cells=True)
    chanlocs = loadmat(MARKER_DIR / "pars.mat", simplify_cells=True)["chanlocs"]
    mapping = dict(loadmat(ROOT / "upstream/MW_EEG_CNN/code_matlab/bs2is.mat", simplify_cells=True)["bs2is"])
    xyz = {mapping[c["labels"]].lower(): [c[k] for k in "XYZ"] for c in chanlocs if c["labels"] in mapping}
    ids = marker["bands"][0]["chans"].astype(int).tolist()
    sensors = [mapping[chanlocs[i - 1]["labels"]] for i in ids]
    assert sensors == ["PO7", "Pz", "PO8", "Fz"]
    # Use measured Pz and Fz without spatial smoothing.
    A = _make_interpolation_matrix(
        np.array([xyz[n.lower()] for n in names]), np.array([xyz["po7"], xyz["po8"]])
    )
    M = np.eye(32)[[0, names.index("Pz"), 0, names.index("Fz")]]
    M[[0, 2]] = A
    z = M @ x
    features, missing = [], {}
    for erp in marker["erps"]:
        for ch in np.atleast_1d(erp["chans"]):
            jj = ids.index(ch)
            feats = wavelet_peak(z[:, jj], erp)
            missing[erp["name"] + "_" + sensors[jj]] = int((feats[:, 1] == 0).sum())
            features.append(feats)
    for band in marker["bands"]:
        lo, hi = band["range"].astype(float)
        order = round(3 * FS / lo)
        b = signal.firls(order + 1, [0, 0.8 * lo, lo, hi, 1.2 * hi, FS / 2], [0, 0, 1, 1, 0, 0], fs=FS)
        # Filtering the identity once gives the operator used by hilbertFilter.m.
        I = np.pad(np.eye(360), ((0, 0), (0, max(3 * order + 1 - 360, 0))))
        H = signal.hilbert(signal.filtfilt(b, [1.0], I, axis=-1, padlen=3 * order)[:, :360])
        analytic = (z.reshape(-1, 360) @ H).reshape(z.shape)
        for win in (slice(0, 103), slice(102, 257)):
            u = analytic[:, :, win]
            features.append(np.mean(abs(u) ** 2, axis=-1))
            ph = np.exp(1j * np.angle(u))
            features.append(
                np.stack(
                    [abs(np.mean(ph[:, i] * ph[:, j].conj(), axis=1)) for i, j in combinations(range(4), 2)],
                    axis=1,
                )
            )
    return np.concatenate(features, axis=1), dict(
        paper="https://doi.org/10.3758/s13415-019-00707-1",
        upstream="https://github.com/christina109/mind_wandering_EEG/tree/969f082d76e570fdaa7756c109e9f60123f6e74c",
        source="Jin et al. (2019), MATLAB feature extraction and feat_modelling2.R",
        sensors_interpolated=["PO7", "PO8"],
        normalization="Within participant, visit and task, then rescaled on the oversampled training set",
        missing_peaks="Drop incomplete training windows. Impute test peaks with stratum means, falling back to training means.",
        zero_peak_counts=missing,
        sensors=sensors,
        montage=names,
        mixing=M,
        features="P1 N1 at PO7 PO8 and P3 at Pz (value, lag, scale), 4-8/8.5-12 Hz power + 6 pair ISPC before (-400..0) and after (0..600 ms) event; nearest samples, inclusive.",
    )


def regional_erp_features(x, names):
    regions = [["O1", "Oz", "O2"], ["P7", "PO3", "PO4", "P8"], ["P3", "Pz", "P4"], ["F3", "Fz", "F4"]]
    z = np.stack([x[:, [names.index(n) for n in r]].mean(axis=1, dtype=float) for r in regions], 1)
    z -= z[:, :, (TIME >= -100) & (TIME < 0)].mean(2, keepdims=True)
    v = np.stack([z[:, :, (TIME > t) & (TIME <= t + 25)].mean(2) for t in range(0, 600, 25)], 2)
    v -= v[:, :, :1].copy()
    return v.reshape(len(x), 96), dict(
        paper="https://doi.org/10.1016/j.neuroimage.2020.117412",
        upstream="https://osf.io/43dp5/",
        source="Groot et al. (2021), EEG adaptation of OSF rxfh3 and ec543",
        features="Regional ERPs in 24 bins of 25 ms. Subtract the first bin and retain the remaining 23.",
        regions=regions,
        normalization="Regional SD across windows and bins within each participant, visit and task",
        selection="Linear SVM recursive feature elimination on each training fold",
        rfe_sizes=SIZES,
        rfe_linear_C=1,
        rfe_step=1,
        rfe_choice="Largest subset with mean inner accuracy less than 0.001 below the maximum",
    )


def bandpower_features(x, names):
    # Seven-cycle Hann kernels at 50 ms intervals.
    t = np.arange(360) / FS
    cols, widths = [], {}
    for band in ((2, 3), (4, 7), (8, 13)):
        powers = []
        for f in range(band[0], band[1] + 1):
            half = min(7 / f, t[-1]) / 2
            centres = np.arange(half, t[-1] - half + 1e-8, 0.05)
            widths[f] = dict(seconds=2 * half, n_centres=len(centres))
            d = t - centres[:, None]
            h = (1 + np.cos(np.pi * np.clip(d / half, -1, 1))) / 2
            kernel = h * np.exp(-2j * np.pi * f * d) / np.linalg.norm(h, axis=1, keepdims=True)
            p = np.zeros((len(x), 32))
            for i in range(0, len(x), 128):
                flat = x[i : i + 128].reshape(-1, 360)
                p[i : i + len(x[i : i + 128])] = (abs(flat @ kernel.T) ** 2).mean(axis=-1).reshape(-1, 32)
            powers.append(p)
        cols.append(np.mean(powers, axis=0))
    return np.concatenate(cols, axis=1), dict(
        paper="https://doi.org/10.1002/hbm.25789",
        source="Polychroni et al., sections 2.6 and 2.7",
        features="Mean power at 2–3, 4–7 and 8–13 Hz across complete Hann kernels in each EEG epoch",
        normalization="Training-set z-scores before random class undersampling",
        kernels=widths,
        kernel="linear",
        C=1.0,
    )


def personal_representation(name, z, a, cfg):
    """Normalize within participant, visit and task using unlabeled windows."""
    strata = np.unique(a[:, :3], axis=0, return_inverse=True)[1].ravel()
    z = z.copy()
    if name == "Groot":
        g = z.reshape(-1, 4, 24)
        for cell in np.unique(strata):
            idx = strata == cell
            sigma = np.std(g[idx], axis=(0, 2))
            assert (sigma > 0).all()
            g[idx] /= sigma[None, :, None]
        return g[:, :, 1:].reshape(len(g), 92)
    if name != "Jin":
        return z
    # Exclude missing peaks in training. Impute only the missing triplet at test time.
    peaks = z[:, :15].reshape(len(z), 5, 3)
    missed = peaks[:, :, 1] == 0
    peaks[missed] = np.nan
    cfg["missing_peak_windows"] = int(missed.any(1).sum())
    for cell in np.unique(strata):
        idx = strata == cell

        block = z[idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            n = np.isfinite(block).sum(0)
            mu = np.nansum(block, 0) / np.maximum(n, 1)
            sigma = np.sqrt(np.nansum((block - mu) ** 2, 0) / np.maximum(n - 1, 1))
            z[idx] = np.where(n > 0, (block - mu) / np.where(sigma > 0, sigma, 1), np.inf)
    return z


def prepare(method, z, y, tr, va, seed):
    if method == "Jin":
        tr = tr[np.isfinite(z[tr]).all(1)]
        q = np.where(np.isfinite(z), z, 0.0)

        for col in np.flatnonzero(np.isinf(z[va]).any(0)):
            q[va[np.isinf(z[va, col])], col] = q[tr, col].mean()
    elif method == "Groot":
        q = z
    else:
        q = StandardScaler().fit(z[tr]).transform(z)
    if method in ("Jin", "Polychroni"):
        rng = np.random.RandomState(seed)
        ids = [tr[y[tr] == state] for state in (0, 1)]
        n = [len(i) for i in ids]
        if method == "Jin":
            minority = ids[np.argmin(n)]
            copies, remainder = divmod(max(n) - min(n), len(minority))
            tr = np.r_[tr, np.tile(minority, copies), rng.choice(minority, remainder, replace=False)]
            # Match the sample standard deviation in R scale().
            q = (q - q[tr].mean(0)) / q[tr].std(0, ddof=1)
        else:
            tr = np.concatenate([rng.choice(i, min(n), replace=False) for i in ids])
        rng.shuffle(tr)
    return q[tr], y[tr], q[va]


def ranks(x, y):
    return np.argsort(
        RFE(LinearSVC(dual=False, max_iter=5000), n_features_to_select=1, step=1).fit(x, y).ranking_
    )


def inner(name, z, y, folds, f, k, best=None):
    tr = np.flatnonzero((folds != f) & (folds != k))
    va = np.flatnonzero(folds == k)
    u, b, v = prepare(name, z, y, tr, va, 36 + f)
    if best is not None:
        rank = ranks(u, b)
        return [
            (SVC(C=best[0], gamma=best[1]).fit(u[:, rank[:n]], b).predict(v[:, rank[:n]]) == y[va]).mean()
            for n in SIZES
        ]
    dist = cdist(u, u, "sqeuclidean")
    test = cdist(v, u, "sqeuclidean")
    cs, gs = GRIDS[name]
    vals = []
    for g in gs:
        ker = np.exp(-(2.0**g) * dist)
        tst = np.exp(-(2.0**g) * test)
        for c in cs:
            pred = SVC(kernel="precomputed", C=2.0**c, cache_size=128).fit(ker, b).predict(tst)
            vals.append((pred == y[va]).mean() if name == "Jin" else f1_score(y[va], pred, zero_division=0))
    return vals


def run(name, x, a, names, cached=None):
    extractors = {
        "Jin": erp_and_phase_features,
        "Polychroni": bandpower_features,
        "Groot": regional_erp_features,
    }
    z, cfg = extractors[name](x, names)
    assert np.isfinite(z).all()
    z = personal_representation(name, z, a, cfg)
    y, folds = a[:, 8].astype(int), a[:, 9].astype(int)
    assert all(len(np.unique(a[folds == i, 0])) == 6 for i in range(5))
    assert all(len(np.unique(folds[a[:, 0] == p])) == 1 for p in np.unique(a[:, 0]))
    pred = np.full(len(y), np.nan)
    cfg.update(
        n_features=z.shape[1],
        classifier="SVC",
        positive_label=1,
        folds=[],
    )
    if name in GRIDS:
        cs, gs = GRIDS[name]
        cfg.update(
            kernel="rbf",
            C_log2=cs,
            gamma_log2=gs,
            inner_metric="accuracy" if name == "Jin" else "F1",
            grid_size=len(cs) * len(gs),
        )
    with ThreadPoolExecutor(max_workers=4) as pool:
        for f in range(5):
            tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            u, b, v = prepare(name, z, y, tr, va, 36 + f)
            record = dict(
                complete_train=int(np.isfinite(z[tr]).all(1).sum()),
                complete_test=int(np.isfinite(z[va]).all(1).sum()),
                fold=f,
                seed=36 + f,
                train_windows=len(tr),
                fit_class_counts=np.bincount(b),
                test_windows=len(va),
            )
            if name == "Polychroni":
                clf = SVC(kernel="linear", C=1.0)
            else:
                ks = [k for k in range(5) if k != f]
                if cached is None:
                    metric = np.mean(list(pool.map(lambda k: inner(name, z, y, folds, f, k), ks)), axis=0)
                else:
                    assert name == "Groot" and cached[f]["fold"] == f
                    metric = np.ravel(cached[f]["grid_scores"])
                ig, ic = divmod(int(metric.argmax()), len(cs))
                best = 2.0 ** cs[ic], 2.0 ** gs[ig]
                record.update(C=best[0], gamma=best[1], grid_scores=metric.reshape(len(gs), len(cs)))
                if name == "Groot":
                    if cached is None:
                        acc = np.mean(
                            list(pool.map(lambda k: inner(name, z, y, folds, f, k, best), ks)), axis=0
                        )
                    else:
                        assert best == (cached[f]["C"], cached[f]["gamma"])
                        acc = np.array(cached[f]["rfe_accuracy"])
                    size = SIZES[np.flatnonzero(acc.max() - acc < 0.001)[-1]]
                    record.update(
                        strict_max_count=SIZES[acc.argmax()], count_changed=size != SIZES[acc.argmax()]
                    )
                    sel = ranks(u, b)[:size]
                    u, v = u[:, sel], v[:, sel]
                    record.update(
                        rfe_accuracy=acc,
                        retained=size,
                        selected_region_bin_indices=(sel // 23 * 24 + sel % 23 + 1),
                    )
                clf = SVC(C=best[0], gamma=best[1])
            clf.fit(u, b)
            assert np.array_equal(clf.classes_, [0, 1])
            pred[va] = clf.decision_function(v)
            # Positive margins indicate mind wandering.
            assert np.array_equal(pred[va] > 0, clf.predict(v))
            record.update(
                positive_label=1,
                fold_auc=roc_auc_score(y[va], pred[va]),
                confusion_tn_fp_fn_tp=confusion_matrix(y[va], pred[va] > 0).ravel(),
            )
            record["support_vectors_by_class"] = clf.n_support_
            cfg["folds"].append(record)
            print(name, "fold", f, len(va), flush=True)
    save(name, pred, "margin", cfg)


if __name__ == "__main__":
    data_tuple = data()
    for model in sys.argv[1:] or ("Polychroni", "Jin", "Groot"):
        run(model, *data_tuple)
