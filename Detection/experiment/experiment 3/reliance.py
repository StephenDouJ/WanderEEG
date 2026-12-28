"""Matched window exchanges and waveform perturbations."""

import sys

import numpy as np
from scipy.special import logit
from scipy.stats import t
from scipy.spatial.distance import cdist
import pandas as pd
from sklearn.metrics import roc_auc_score
from physiology import OUT, ROOT, data, timeline, CLOCK

sys.path.insert(0, str(ROOT / "model"))
from wandereeg import WanderEEGReadout, ROUTES

TESTS = ["P3", "Alpha", "Theta", "Posterior", "Global alpha"]
VOLTAGE_AND_SPECTRUM = "voltage and spectral features"
SPECTRUM = "spectral features only"


def csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.11g", lineterminator="\n")


def donor_match(X, a, names):
    # Each anchor needs two eligible donors from other reports.
    tl = timeline(a)

    def power(sites, lo, hi):
        x = X[:, [names.index(s) for s in sites]]
        from scipy.signal import periodogram

        hz, p = periodogram(x, fs=256, window=np.hanning(360), detrend="constant", scaling="density", axis=-1)
        return np.log(p[:, :, (hz >= lo) & (hz <= hi)].sum(2, dtype=float) * (hz[1] - hz[0])).mean(1)

    p3 = X[:, names.index("Pz")][:, (CLOCK >= 0.250) & (CLOCK <= 0.600)].mean(1)
    rms = np.sqrt(np.einsum("ijk,ijk->i", X, X) / (32 * 360))
    cov = np.column_stack([p3, power(["Fz", "Pz"], 8.5, 12), power(["F3", "Fz", "F4"], 4, 8), a[:, 4], rms])
    keys = np.column_stack([a[:, [0, 1, 2, 6]], tl[:, 6]])
    cells = np.unique(keys, axis=0, return_inverse=True)[1].ravel()
    strata = np.unique(a[:, :3], axis=0, return_inverse=True)[1].ravel()
    z = cov.copy()
    for b in np.unique(strata):
        m = strata == b
        z[m] = (cov[m] - cov[m].mean(0)) / np.maximum(cov[m].std(0), 1e-10)
    matches = {}
    out = []
    for j, component in enumerate(TESTS[:2]):
        other = np.arange(z.shape[1]) != j
        sets = []
        for c in np.unique(cells):
            ii = np.flatnonzero(cells == c)
            if len(ii) < 3:
                continue
            dist = cdist(z[ii][:, other], z[ii][:, other])
            dist[a[ii, 5, None] == a[ii, 5][None, :]] = np.inf
            order = np.argsort(dist, axis=1, kind="stable")[:, :2]
            g = ii[np.isfinite(dist[np.arange(len(ii)), order[:, 1]])]
            if len(g) == 0:
                continue
            d = ii[order[np.isin(ii, g)]]
            dx = abs(z[d, j] - z[g, None, j])
            k = dx.argmax(1)
            keep = dx[:, 0] != dx[:, 1]
            sets.append(np.c_[g, d[np.arange(len(g)), k], d[np.arange(len(g)), 1 - k]][keep])
        m = np.vstack(sets)
        matches[component] = m
        i, u, v = m.T
        assert np.all(keys[i] == keys[u]) and np.all(keys[i] == keys[v])
        for q, label in enumerate(["P3", "Alpha", "Theta", "trial", "RMS"]):
            out.append(
                dict(
                    marker=component,
                    variable=label,
                    N=len(i),
                    far_mean_abs_z=np.abs(z[i, q] - z[u, q]).mean(),
                    near_mean_abs_z=np.abs(z[i, q] - z[v, q]).mean(),
                    far_raw=np.abs(cov[i, q] - cov[u, q]).mean(),
                    near_raw=np.abs(cov[i, q] - cov[v, q]).mean(),
                )
            )
    csv("donor_balance", out)
    np.savez_compressed(OUT / "donors.npz", **matches)
    return matches


def projection(X, names, component, control):

    idx = lambda s: [names.index(w) for w in s.split()]
    if component == "P3":
        c = idx("Pz")
        w = (CLOCK >= 0.25) & (CLOCK <= 0.60)
        basis = np.zeros(360)
        basis[w] = np.sin((2 if control else 1) * np.pi * np.arange(1, 1 + w.sum()) / (w.sum() + 1))
        basis /= np.linalg.norm(basis)
        part = (X[:, c] @ basis)[..., None] * basis
    elif component == "Posterior":
        c = idx("F3 Fz F4 AF3 AF4" if control else "O1 Oz O2 PO3 PO4")
        part = X[:, c].astype(float)
        part -= part.mean(2, keepdims=True)
    else:
        c = (
            idx("F3 Fz F4")
            if component == "Theta"
            else (idx("Fz Pz") if component == "Alpha" else list(range(32)))
        )
        hz = np.fft.rfftfreq(360, 1 / 256)
        band = (
            np.flatnonzero((hz >= 4) & (hz <= 8))
            if component == "Theta"
            else np.flatnonzero((hz >= 8.5) & (hz <= 12))
        )
        if control:
            band = np.flatnonzero(hz >= 13)[: len(band)]
        col = 2 * np.pi * np.arange(360)[:, None] * band[None, :] / 360
        basis = np.column_stack([np.cos(col), np.sin(col)]) * np.sqrt(2 / 360)
        part = np.empty((len(X), len(c), 360), np.float32)
        for first in range(0, len(X), 160):
            v = X[first : first + 160][:, c]
            part[first : first + 160] = (v @ basis) @ basis.T
    norm = np.sqrt(np.einsum("ijk,ijk->i", part, part, dtype="float64"))
    return c, part, norm


def contrast(label, model, scope, marker, y, s, original, target, control):
    # Compare both perturbations on the same anchor windows.
    y = np.asarray(y, dtype=float)
    mat = np.stack([original, target, control], axis=1)
    loss = np.logaddexp(0, mat * (1 - 2 * y[:, None]))
    q = loss.mean(0)
    ids, who, n = np.unique(s, return_inverse=True, return_counts=True)
    k = len(n)
    d = loss[:, 1] - loss[:, 2]
    sums = np.bincount(who, weights=d)
    means = sums / n
    w = np.random.default_rng(36).multinomial(k, np.ones(k) / k, 10000)
    a, b = np.quantile((w @ sums) / (w @ n), [0.025, 0.975])
    se = np.linalg.norm(sums - n * d.mean()) / len(s) * np.sqrt(k / (k - 1))
    prob = 2 * t.sf(abs(d.mean()) / se, k - 1) if se > 0 else 1.0
    row = dict(
        analysis=label,
        model=model,
        scope=scope,
        marker=marker,
        windows=len(y),
        people=k,
        CE=q[0],
        target_increase=q[1] - q[0],
        control_increase=q[2] - q[0],
        contrast=d.mean(),
        low=a,
        high=b,
        SE=se,
        p=prob,
        people_equal=means.mean(),
        people_positive=(means > 0).sum(),
        holm=np.nan,
    )
    for tag, z in zip(["original", "target", "control"], mat.T):
        row["AUROC_" + tag] = roc_auc_score(y, z)
        row["accuracy_" + tag] = np.mean((z > 0) == y)
        row["changed_" + tag] = np.sum((z > 0) != (original > 0))
        row["mean_absolute_logit_change_" + tag] = np.abs(z - original).mean()
    return row, [
        dict(analysis=label, model=model, scope=scope, marker=marker, participant=g, windows=m, contrast=d0)
        for g, m, d0 in zip(ids, n, means)
    ]


def study():
    from physiology import adjust_fwer

    X, a, names = data()
    outputs = []
    subjects = []

    def add(*args):
        r, ss = contrast(*args)
        outputs.append(r)
        subjects.extend(ss)

    with np.load(OUT.parent / "experiment 1/scores.npz") as z:
        assert np.array_equal(z["trials"], a)
        logits = {m: logit(z["scores"][:, z["models"].tolist().index(m)]) for m in ("META", "Base", "WanderEEG")}
    assert np.isfinite(np.array(list(logits.values()))).all()
    matches = donor_match(X, a, names)
    for model, z in logits.items():
        for component, (i, u, v) in ((key, item.T) for key, item in matches.items()):
            for scope, mask in [
                ("Both", np.ones(len(i), bool)),
                ("SART", a[i, 2] == 0),
                ("VS", a[i, 2] == 1),
            ]:
                add(
                    "whole window",
                    model,
                    scope,
                    component,
                    a[i[mask], 8],
                    a[i[mask], 0],
                    z[i[mask]],
                    z[u[mask]],
                    z[v[mask]],
                )
    readout = WanderEEGReadout(a, names)
    raw = readout.waveform_contributions(X)
    sart = readout.direction_mask & ~readout.vs
    eta = logits["WanderEEG"]
    traces = dict(original=eta, paths=np.array(ROUTES), increment=raw)
    scales = []
    first = len(outputs)
    for marker in TESTS:
        tc, tp, tn = projection(X, names, marker, False)
        cc, cp, cn = projection(X, names, marker, True)
        length = np.minimum(tn, cn)
        updates = []
        for tag, sites, part, norm in [("target", tc, tp, tn), ("control", cc, cp, cn)]:
            factor = length / np.maximum(norm, np.finfo(float).tiny)
            changed = X.copy()
            for i in range(0, len(X), 128):
                sl = slice(i, i + 128)
                changed[sl, sites] -= (part[sl] * factor[sl, None, None]).astype(X.dtype)
            diff = readout.waveform_contributions(changed) - raw
            del changed
            updates.append(eta + diff.sum(1))
            traces[marker.replace(" ", "_") + "_" + tag] = diff
            scales.append(
                dict(
                    marker=marker,
                    arm=tag,
                    channels=" ".join(names[j] for j in sites),
                    median_attenuation=np.median(factor),
                    mean_perturbation_norm=length.mean(),
                    mean_component_norm=norm.mean(),
                )
            )
        del tp, cp
        groups = [("VS", readout.vs)]
        if sart.any() and marker in ("Global alpha", "Posterior", "Theta"):
            groups.append(("SART (directional alpha subset)", sart))
        for scope, mask in groups:
            add(
                "waveform perturbation",
                "WanderEEG",
                scope,
                marker,
                a[mask, 8],
                a[mask, 0],
                eta[mask],
                updates[0][mask],
                updates[1][mask],
            )
        print("Perturbation:", marker, flush=True)
    main = [r for r in outputs[first:] if r["scope"] == "VS" and r["marker"] in TESTS[:4]]
    for row, adj in zip(main, adjust_fwer([r["p"] for r in main])):
        row["holm"] = adj
    csv("reliance", outputs)
    csv("reliance_by_person", subjects)
    csv("perturbation_scale", scales)
    np.savez_compressed(OUT / "path_changes.npz", **traces)
    figure()


def figure():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 9})
    tab = pd.read_csv(OUT / "reliance.csv")
    has = (OUT / "attenuation.csv").is_file()
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.32))
    navy, teal, rust, slate = "#163349", "#00766D", "#B65F2F", "#4C6675"
    for k, (scope, title, xlabel) in enumerate(
        [
            ("Both", "A   Whole-window exchange", "Far − near donor"),
            ("VS", "B   Visual search", "Component − matched control"),
        ]
    ):
        ax = axs[k]
        tb = tab[(tab.scope == scope) & (tab.analysis == ["whole window", "waveform perturbation"][k])]
        if k == 1 and has:
            tb = tb[tb.marker != "Posterior"]
        ax.axvline(0, c=slate, lw=0.9, ls="--")
        labels = []
        for j, r in enumerate(tb.itertuples()):
            c = (
                [teal, rust][r.marker == "Alpha"]
                if k == 0
                else (teal if r.marker != "Global alpha" else slate)
            )
            lo, x, hi = 1000 * np.array([r.low, r.contrast, r.high])
            ax.plot([lo, hi], [j, j], color=c, lw=1.65, solid_capstyle="round")
            ax.scatter(x, j, c=c, s=29, zorder=3)
            labels.append((r.model + "  ·  " if k == 0 else "") + r.marker)
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.45, -0.65)
        ax.tick_params(length=0, colors=navy, pad=5)
        ax.set_title(title, loc="left", fontsize=11, color=navy, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel + "  (10⁻³ nats / window)", color=navy, labelpad=6, fontsize=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", c="#DCE5E9", lw=0.6)
        ax.set_axisbelow(True)
        ax.margins(x=0.10)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.87, bottom=0.36, wspace=0.50)
    if has:
        zone = pd.read_csv(OUT / "attenuation.csv")
        zone = zone[zone.analysis == VOLTAGE_AND_SPECTRUM]
        values = list(zone.contrast * 1000)
        line = "     ".join(
            f"{v}    {x:+.3f}" for v, x in zip(["25%", "50%", "75%", "100%*", "Half swap"], values)
        )
        fig.text(
            0.02, 0.155, "Posterior − frontal, voltage and spectrum     " + line, color=navy, fontsize=9, weight="bold"
        )
        fig.text(
            0.02,
            0.101,
            "* At 100% attenuation, constant half-windows can distort log power.",
            color=rust,
            fontsize=9,
        )
    fig.text(
        0.02,
        0.043,
        "Positive values indicate greater loss. Bars are 95% participant bootstrap intervals. Panel B holds all other model paths fixed.",
        color=slate,
        fontsize=9,
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT / ("reliance." + ext), dpi=280, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


def sensitivity():
    X, a, names = data()
    readout = WanderEEGReadout(a, names)
    mask = readout.vs
    with np.load(OUT / "path_changes.npz") as h:
        eta = h["original"]
        base = h["increment"]
        reference = [h["Posterior_" + tag] for tag in ("target", "control")]
    details = []
    results = []
    log = []
    tc, tp, tn = projection(X, names, "Posterior", False)
    cc, cp, cn = projection(X, names, "Posterior", True)
    length = np.minimum(tn, cn)
    y = a[mask, 8].astype(float)

    def loss(x):
        return np.logaddexp(0, x[mask] * (1 - 2 * y))

    for level in [0.25, 0.5, 0.75, 1.0, "exchange"]:
        parts = []
        for tag, c, part, norm, arch in [
            ("target", tc, tp, tn, reference[0]),
            ("control", cc, cp, cn, reference[1]),
        ]:
            z = X.copy()
            r = length / norm
            if level == "exchange":
                z[:, c] = np.roll(X[:, c], 180, axis=-1)
            else:
                z[:, c] -= (part * (level * r)[:, None, None]).astype(X.dtype)
            remaining = z[mask][:, c].astype(float)
            relative = np.linalg.norm(remaining - remaining.mean(-1, keepdims=True), axis=(1, 2)) / norm[mask]
            d = readout.waveform_contributions(z) - base
            if level == 1.0:
                np.testing.assert_allclose(d, arch, atol=1e-10)
            logpower = readout.power[mask][:, c]
            info = dict(
                level=level,
                arm=tag,
                windows=int(mask.sum()),
                near_constant=int((relative < 1e-6).sum()),
                min_relative_rms=relative.min(),
                median_relative_rms=np.median(relative),
                floor_windows=int(
                    (logpower <= np.log(np.finfo(float).tiny) + 1e-6).any(axis=(1, 2, 3)).sum()
                ),
                min_logpower=logpower.min(),
                tiny_power_windows=int((logpower < -40).any(axis=(1, 2, 3)).sum()),
                mean_L2_change=np.linalg.norm(remaining - X[mask][:, c], axis=(1, 2)).mean(),
            )
            for n, q in list(zip(ROUTES[1:], d[mask, 1:].T)) + [("total", d[mask].sum(1))]:
                details.append(
                    dict(
                        **info,
                        path=n,
                        mean_abs_change=abs(q).mean(),
                        q99=np.quantile(abs(q), 0.99),
                        maximum=abs(q).max(),
                        larger_one=(abs(q) > 1).sum(),
                    )
                )
            parts.append(d)
            del z, remaining
        for label, start in [(VOLTAGE_AND_SPECTRUM, 1), (SPECTRUM, 2)]:
            new = [eta + p[:, start:].sum(1) for p in parts]
            row, sub = contrast(
                label, "WanderEEG", "VS", level, y, a[mask, 0], eta[mask], new[0][mask], new[1][mask]
            )
            row["dominant_windows_target"] = int((abs(new[0][mask] - eta[mask]) > 1).sum())
            row["dominant_contribution"] = (
                np.sum((loss(new[0]) - loss(new[1])) * (abs(new[0][mask] - eta[mask]) > 1)) / mask.sum()
            )
            results.append(row)
            log.extend(sub)
        print("sensitivity", level, results[-2]["contrast"], results[-1]["contrast"], flush=True)
    csv("attenuation", results)
    csv("attenuation_diagnostics", details)
    csv("attenuation_by_person", log)
    figure()


def boundary():
    X, a, names = data()
    vs = a[:, 2] == 1
    X = X[vs]
    terms = [projection(X, names, "Posterior", arm) for arm in (False, True)]
    common = np.minimum(terms[0][2], terms[1][2])
    diag = []
    with np.load(OUT / "path_changes.npz") as cache:
        for tag, (sites, power, norm) in zip(("target", "control"), terms):
            var = X[:, sites] - (power * (common / norm)[:, None, None]).astype(X.dtype)
            flat = np.ptp(var.reshape(len(X), 5, 2, 180), axis=-1) == 0
            half = np.any(np.logical_xor(flat[:, :, 0], flat[:, :, 1]), axis=1)
            logdiff = np.abs(cache["Posterior_" + tag][vs].sum(1))
            high = logdiff > 1
            diag.append(
                dict(
                    arm=tag,
                    n=len(half),
                    one_constant_half=half.sum(),
                    abs_logit_change_gt_1=high.sum(),
                    one_constant_half_and_change_gt_1=(high & half).sum(),
                    max_abs_logit_change_other_windows=logdiff[~half].max(),
                )
            )
    print(diag, flush=True)
    csv("constant_half", diag)
    figure()


if __name__ == "__main__":
    if "--figure" in sys.argv:
        figure()
    elif "--boundary" in sys.argv:
        boundary()
    elif "--sensitivity" in sys.argv:
        sensitivity()
    else:
        study()
