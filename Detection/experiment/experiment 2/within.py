"""Pairwise discrimination and report-level models for held-out participants."""

from pathlib import Path
import os, sys, hashlib, json

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, roots_hermitenorm
from scipy.stats import t
from sklearn.metrics import roc_auc_score
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "model"))
from reports import blocks

SCORES = OUT.parent / "experiment 1/scores.npz"
LABELS = (
    "Different tasks",
    "Same task, different people",
    "Same person/task, different visits",
    "Same person/visit/task",
    "Overall",
)
SEED = 36
B = 10_000


def summarize(records, fields, v):
    """Row 0 is the point estimate, rows 1..B cluster resamples."""
    for j, name in enumerate(fields):
        records[name] = v[0, j]
        records[name + "_lo"], records[name + "_hi"] = np.quantile(v[1 : B + 1, j], [0.025, 0.975])


def pair_results(a, models, score, reference):
    y = a[:, 8].astype(bool)
    cells, group = np.unique(a[:, [0, 1, 2, 9]], axis=0, return_inverse=True)
    persons, si = np.unique(cells[:, 0], return_inverse=True)
    n = len(persons)
    assert n == 30 and len(cells) == 120
    task = cells[:, 2]
    same_task = task[:, None] == task[None, :]
    same_person = si[:, None] == si[None, :]
    same_fold = cells[:, 3, None] == cells[None, :, 3]
    local = np.eye(len(cells), dtype=bool)
    layer = np.select([~same_task, ~same_person, ~local], [0, 1, 2], default=3)
    index = ((layer * n + si[:, None]) * n + si[None, :]).ravel()
    p, q = group[y], group[~y]
    count = np.outer(np.bincount(p, minlength=len(cells)), np.bincount(q, minlength=len(cells)))
    wins = np.empty((len(models), *count.shape))
    for m, s in enumerate(score.T):
        pos, neg = s[y], s[~y]
        for j in range(len(cells)):
            x = np.sort(neg[q == j])
            credit = 0.5 * (np.searchsorted(x, pos, "left") + np.searchsorted(x, pos, "right"))
            wins[m, :, j] = np.bincount(p, credit, minlength=len(cells))
        assert abs(wins[m].sum() / count.sum() - roc_auc_score(y, s)) < 1e-12
    assert count.sum() == 6261944 and np.trace(count) == 35635
    assert np.count_nonzero(np.diag(count)) == 114
    # A resampled participant contributes m_i copies of each within-person pair.
    # Cross-person pairs have multiplicity m_i * m_j.
    rng = np.random.default_rng(SEED)
    freq = np.vstack([np.ones((1, n)), rng.multinomial(n, np.ones(n) / n, size=B), 1 - np.eye(n)])
    weight = freq[:, :, None] * freq[:, None, :]
    weight[:, np.arange(n), np.arange(n)] = freq

    def pool(x):
        return np.bincount(index, x.ravel(), minlength=4 * n * n).reshape(4, n * n)

    records, deletion = [], []
    for subset, mask in (("all", 1), ("same_outer_fold", same_fold), ("repeated_window_sample", 1)):
        if subset == "repeated_window_sample":
            weight[:, np.arange(n), np.arange(n)] = freq**2
        pairs = weight.reshape(len(freq), -1) @ pool(count * mask).T
        pairs = np.c_[pairs, pairs.sum(1)]
        assert np.all(pairs > 0)
        support = pairs / pairs[:, [-1]]
        won = np.stack([weight.reshape(len(freq), -1) @ pool(x * mask).T for x in wins], axis=2)
        won = np.concatenate([won, won.sum(axis=1, keepdims=True)], axis=1)
        auc = won / pairs[:, :, None]
        lift = auc - auc[:, :, [reference]]
        contrib = lift * support[:, :, None]
        assert np.allclose(contrib[:, :4].sum(1), lift[:, 4], atol=1e-12)
        for m, model in enumerate(models):
            for l, name in enumerate(LABELS):
                r = dict(
                    model=model,
                    subset=subset,
                    layer=l + 1,
                    comparison=name,
                    n_pairs=int(pairs[0, l]),
                    wins_half_ties=won[0, l, m],
                )
                summarize(
                    r,
                    ["weight", "auc", "difference_vs_Base", "contribution"],
                    np.c_[support[:, l], auc[:, l, m], lift[:, l, m], contrib[:, l, m]],
                )
                records.append(r)
                if subset == "all":
                    for h, person in enumerate(persons):
                        deletion.append(
                            dict(
                                model=model,
                                comparison=name,
                                excluded=person,
                                auc=auc[-n + h, l, m],
                                difference_vs_Base=lift[-n + h, l, m],
                                change_vs_full=lift[-n + h, l, m] - lift[0, l, m],
                            )
                        )
    local_count = np.bincount(si, np.diag(count))
    local_wins = np.stack([np.bincount(si, np.diag(x)) for x in wins]).T
    valid = local_count > 0
    subject = local_wins[valid] / local_count[valid, None]
    by_person = pd.DataFrame(subject, columns=models)
    by_person.insert(0, "n_pairs", local_count[valid].astype(int))
    by_person.insert(0, "person", persons[valid])
    by_person["WanderEEG_minus_Base"] = by_person["WanderEEG"] - by_person.Base
    by_person.to_csv(OUT / "person_auc.csv", index=False, lineterminator="\n")
    v = freq[:, valid] @ subject / freq[:, valid].sum(1, keepdims=True)
    equal = []
    for i, name in enumerate(models):
        diff = subject[:, i] - subject[:, reference]
        r = dict(
            model=name, people=sum(valid), higher=sum(diff > 0), equal=sum(diff == 0), lower=sum(diff < 0)
        )
        summarize(r, ["auc", "difference_vs_Base"], np.c_[v[:, i], v[:, i] - v[:, reference]])
        equal.append(r)
    pd.DataFrame(equal).to_csv(OUT / "equal_person.csv", index=False, lineterminator="\n")
    pd.DataFrame(deletion).to_csv(OUT / "leave_one_person_out.csv", index=False, lineterminator="\n")
    table = pd.DataFrame(records)
    table.to_csv(OUT / "pair_auc.csv", index=False, lineterminator="\n")
    return table[table.subset.eq("all")], by_person


def sandwich(fun, theta, active):
    """Cluster score sandwich, numerical observed information, free parameters only."""
    ll, s = fun(theta)
    idx = np.flatnonzero(active)
    delta = 1e-5 * np.maximum(1, abs(theta))
    info = np.empty((len(idx), len(idx)))
    for j, k in enumerate(idx):
        step = np.eye(len(theta))[k] * delta[k]
        info[j] = (fun(theta - step)[1] - fun(theta + step)[1]).sum(0)[idx] / (2 * delta[k])
    info = (info + info.T) / 2
    bread = np.linalg.inv(info)
    influence = s[:, idx] @ bread.T
    cov = influence.T @ influence * len(s) / (len(s) - 1)
    se = np.full(len(theta), np.nan)
    se[idx] = np.sqrt(np.diag(cov))
    return se, dict(
        log_likelihood=ll.sum(),
        max_score=abs(s[:, idx].sum(0)).max(),
        min_information_eigenvalue=np.linalg.eigvalsh(info).min(),
        clusters=len(s),
    )


def fit(fun, init, bounds=None):
    def objective(p):
        ll, s = fun(p)
        return -ll.sum(), -s.sum(0)

    return minimize(
        objective,
        init,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=dict(gtol=2e-7, ftol=1e-13, maxiter=240, maxls=35),
    )


def glmm(y, X, person, visit):
    """Integrate correlated visit intercepts with adaptive Gauss–Hermite quadrature."""

    n = person.max() + 1
    pair = person * 2 + visit
    assert np.all(np.diff(pair) >= 0) and len(np.unique(pair)) == 2 * n
    starts = np.r_[0, np.flatnonzero(np.diff(person)) + 1]
    axis = np.array([1.0, -1.0]) / np.sqrt(2)

    def integrator(K):
        grid, w = roots_hermitenorm(K)
        nodes = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
        logw = np.log(np.outer(w, w).ravel() / (2 * np.pi)) + 0.5 * (nodes**2).sum(1)

        def values(par):
            sigma, tau = par[-2:]
            amp = np.hypot(sigma, tau / np.sqrt(2))
            L = np.stack([np.full(2, amp), axis * tau], axis=1)
            base = X @ par[:-2]
            u = np.zeros((n, 2))
            for _ in range(45):
                p = expit(base + (u @ L.T)[person, visit])
                g = np.bincount(pair, y - p).reshape(n, 2) @ L - u
                curvature = np.bincount(pair, p * (1 - p)).reshape(n, 2)
                H = np.eye(2) + L.T @ (L * curvature[:, :, None])
                step = np.linalg.solve(H, g[:, :, None])[:, :, 0]
                if np.max(abs(step)) < 1e-10:
                    break
                u += step / np.maximum(1, np.linalg.norm(step, axis=1, keepdims=True) / 1.5)
            else:
                raise ArithmeticError("Posterior mode did not converge")
            C = np.linalg.cholesky(H)
            latent = u[:, None, :] + nodes @ np.linalg.inv(C)
            shift = latent @ L.T
            z = base[:, None] + shift[person, :, visit]
            cond = y[:, None] * z - np.logaddexp(0, z)
            terms = (
                np.add.reduceat(cond, starts, axis=0)
                + logw
                - 0.5 * (latent**2).sum(2)
                - np.log(np.linalg.det(C))[:, None]
            )
            ll = logsumexp(terms, axis=1)
            posterior = np.exp(terms - ll[:, None])
            resid = (y[:, None] - expit(z)) * posterior[person]
            fixed = np.add.reduceat(resid.sum(1)[:, None] * X, starts, axis=0)
            common = np.add.reduceat((resid * latent[person, :, 0]).sum(1), starts) / max(amp, 1e-12)
            contrast = np.add.reduceat((resid * latent[person, :, 1]).sum(1) * axis[visit], starts)
            return ll, np.c_[fixed, sigma * common, tau * common / 2 + contrast]

        return values

    bounds = [(None, None)] * X.shape[1] + [(0, None)] * 2
    start = np.r_[logit(y.mean()), np.zeros(X.shape[1] - 1), 0.6, 0.4]
    coarse = fit(integrator(9), start, bounds)
    fun = integrator(13)
    fine = fit(fun, coarse.x, bounds)
    active = np.r_[np.ones(X.shape[1], bool), fine.x[-2:] > 1e-6]
    se, info = sandwich(fun, fine.x, active)
    info.update(
        converged=bool(fine.success),
        message=str(fine.message),
        sigma_person=fine.x[-2],
        sigma_person_visit=fine.x[-1],
        at_boundary=not active.all(),
        max_fixed_change_q9_q13=abs(fine.x[:-2] - coarse.x[:-2]).max(),
        quadrature=13,
    )
    return fine.x, se, info


def conditional(y, W, controls, group, persons):
    """Exact conditional logit via elementary symmetric sums and reverse differentiation.
    Condition on the observed positive count of each person-visit-task stratum.
    """
    full = np.c_[W, controls]
    rows = [np.flatnonzero(group == g) for g in np.unique(group)]
    usable = [ix for ix in rows if 0 < y[ix].sum() < len(ix)]
    centered = np.concatenate([full[ix] - full[ix].mean(0) for ix in usable])
    keep = qr(centered, mode="economic", pivoting=True)[2][: np.linalg.matrix_rank(centered)]
    keep = np.sort(keep)
    assert keep[0] == 0
    # Reversing the minority outcome also reverses the design.
    G, R = len(usable), max(map(len, usable))
    z = np.zeros((G, R, len(keep)))
    obs = np.zeros((G, R))
    valid = np.zeros((G, R), bool)
    clusters, cid = np.unique([persons[ix[0]] for ix in usable], return_inverse=True)
    for i, ix in enumerate(usable):
        sign = 1 if y[ix].mean() <= 0.5 else -1
        z[i, : len(ix)] = sign * (full[ix] - full[ix].mean(0))[:, keep]
        obs[i, : len(ix)] = y[ix] if sign == 1 else 1 - y[ix]
        valid[i, : len(ix)] = True
    n = obs.sum(1).astype(int)
    K = n.max()

    def values(p):
        eta = z @ p
        a = np.exp(np.where(valid, eta - eta.max(1, keepdims=True), -np.inf))
        F = np.zeros((R + 1, G, K + 1))
        F[:, :, 0] = 1
        for j in range(R):
            F[j + 1, :, 1:] = F[j, :, 1:] + a[:, j, None] * F[j, :, :-1]
        Z = F[-1, np.arange(G), n]
        ll = (eta * obs).sum(1) - n * eta.max(1) - np.log(Z)
        b = np.zeros_like(F[-1])
        b[np.arange(G), n] = 1 / Z
        expected = np.zeros_like(eta)
        for j in range(R - 1, -1, -1):
            expected[:, j] = a[:, j] * (F[j, :, :-1] * b[:, 1:]).sum(1)
            b[:, :-1] += a[:, j, None] * b[:, 1:]
        sc = np.einsum("grd,gr->gd", z, obs - expected)
        scores = np.zeros((len(clusters), len(p)))
        np.add.at(scores, cid, sc)
        return np.bincount(cid, ll), scores

    opt = fit(values, np.zeros(len(keep)))
    se, info = sandwich(values, opt.x, np.ones(len(keep), bool))
    info.update(
        converged=bool(opt.success),
        message=str(opt.message),
        informative_strata=G,
        excluded_constant_strata=len(rows) - G,
        reports=int(valid.sum()),
        original_columns=full.shape[1],
        retained_columns=keep.tolist(),
    )
    return opt.x, se, info


def report_results(data, models, score, kinds):
    m, r = data["m"], data["r"]
    assert len(r) == 2685 and np.array_equal(np.unique(m), np.arange(5145))
    y = data["y"][m[:, 0]].astype(float)
    assert np.array_equal(y, data["y"][m[:, 1]])
    person = np.unique(r[:, 0], return_inverse=True)[1]
    visit = np.unique(r[:, 1], return_inverse=True)[1]
    task = r[:, 2].astype(float)
    group = np.unique(r[:, :3], axis=0, return_inverse=True)[1]
    position = np.full(len(r), -1, int)
    for route in data["routes"]:
        position[route["test"]] = route["position"]
    assert position.min() == 0 and position.max() == 2
    phase = data["context"][m[:, 0], 1]
    sig = data["signature"]
    controls = np.c_[np.eye(sig.max() + 1)[sig], np.eye(3)[position][:, 1:], phase]
    results, diagnostics = [], []
    for model, raw, kind in zip(models, score.T, kinds):
        assert kind in ("margin", "prob")
        v = raw.copy()
        n_boundary = 0
        if kind == "prob":
            n_boundary = ((raw == 0) | (raw == 1)).sum()
            v = logit(np.clip(v, 1e-6, 1 - 1e-6))
        # A singleton repeats its index, so averaging still gives one observation.
        av = v[m].mean(1)
        Bavg = np.bincount(group, av) / np.bincount(group)
        between = Bavg[group]
        within = av - between
        assert np.max(abs(np.bincount(group, within))) < 1e-8
        sd = np.std([between, within], axis=1)
        meta = dict(
            model=model,
            sd_between=sd[0],
            sd_within=sd[1],
            sd_total=av.std(),
            probability_endpoints=n_boundary,
            unique_window_scores=len(np.unique(raw)),
            unique_report_scores=len(np.unique(av)),
            window_range=[raw.min(), raw.max()],
        )
        for family in ("mixed", "conditional"):
            try:
                if sd[1] <= np.finfo(float).eps or (family == "mixed" and sd[0] <= np.finfo(float).eps):
                    raise ArithmeticError("No variation at the required component scale")
                W = within / sd[1]
                if family == "mixed":
                    X = np.c_[np.ones(len(y)), task, (between - between.mean()) / sd[0], W]
                    theta, se, info = glmm(y, X, person, visit)
                else:
                    theta, se, info = conditional(y, W, controls, group, person)
                if not np.isfinite(theta).all() or not np.isfinite(se[:1]).all():
                    raise ArithmeticError("Nonfinite parameters or standard errors")
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                diagnostics.append(dict(**meta, family=family, converged=False, message=str(exc)))
                print(model, family, str(exc), flush=True)
                continue
            diagnostics.append(dict(**meta, family=family, parameters=theta, **info))
            print(model, family, "score norm %.3g" % info["max_score"], info["converged"], flush=True)
            crit = t.ppf(0.975, info["clusters"] - 1)
            terms = (
                [(2, "between", sd[0]), (3, "within", sd[1])] if family == "mixed" else [(0, "within", sd[1])]
            )
            for idx, term, scale in terms:
                eff = theta[idx]
                s = se[idx]
                row = dict(
                    model=model,
                    family=family,
                    term=term,
                    score_type="mean_logit" if kind == "prob" else "mean_margin",
                    n_reports=info.get("reports", len(y)),
                    people=info["clusters"],
                    component_sd=scale,
                    total_sd=av.std(),
                    beta_per_sd=eff,
                    se_per_sd=s,
                    beta_raw=eff / scale,
                    se_raw=s / scale,
                )
                for unit, factor in [
                    ("component_sd", 1.0),
                    ("raw", 1 / scale),
                    ("total_sd", av.std() / scale),
                ]:
                    with np.errstate(over="ignore"):
                        ci = np.exp((eff + np.array([0, -1, 1]) * crit * s) * factor)
                    ci[~np.isfinite(ci)] = np.nan
                    for suffix, val in zip(["", "_lo", "_hi"], ci):
                        row["or_" + unit + suffix] = val
                results.append(row)
        pd.DataFrame(results).to_csv(OUT / "report_odds.csv", index=False, lineterminator="\n")
        (OUT / "fit.json").write_text(
            json.dumps(
                diagnostics,
                indent=2,
                allow_nan=False,
                default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item(),
            ),
            encoding="utf8",
        )
    return pd.DataFrame(results)


def figure(pairs, by_person, odds):

    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter

    ink = "#142F43"
    teal = "#007D77"
    cool = "#647A96"
    rust = "#BF5931"
    light = "#D8E3E9"
    muted = "#51677A"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
        }
    )
    f = plt.figure(figsize=(11.5, 7.9), facecolor="white")

    def tag(x, y, letter, title, desc):
        f.text(x, y, letter, color=teal, fontsize=15.4, weight="bold", va="baseline")
        f.text(x + 0.030, y, title, color=ink, fontsize=13.4, weight="bold", va="baseline")
        f.text(x, y - 0.032, desc, color=muted, fontsize=10, va="baseline")

    def rule(y):
        f.add_artist(Line2D([0.016, 0.989], [y, y], lw=0.9, color=light, transform=f.transFigure))

    def forest(rect, ticks, xlim, zero):
        ax = f.add_axes(rect)
        ax.set(yticks=[], xlim=xlim, xticks=ticks)
        ax.tick_params(length=0, pad=5, labelsize=9.5)
        ax.grid(axis="x", color="#E6EDF0", lw=0.7, zorder=-5)
        ax.set_axisbelow(True)
        ax.axvline(zero, ls=(0, (3.5, 2.4)), lw=1.15, color="#8195A3", zorder=0)
        return ax

    def dot(ax, x, lo, hi, y, col, mark):
        ax.plot([lo, hi], [y, y], lw=1.75, color=col, solid_capstyle="round", zorder=2)
        ax.scatter(
            [x],
            [y],
            color=col,
            marker=mark,
            s=47 if mark == "o" else 38,
            edgecolors="white",
            linewidths=0.75,
            zorder=4,
        )

    def label(ax, x, y, s, color=ink, bold=False, ha="left", fs=10):
        ax.text(
            x,
            y,
            s,
            color=color,
            fontsize=fs,
            fontweight="bold" if bold else "normal",
            ha=ha,
            va="center",
            transform=ax.get_yaxis_transform(),
            clip_on=False,
        )

    tag(0.016, 0.956, "A", "Discrimination by context", "AUROC (%)   ·   Dashed line indicates chance")
    tag(
        0.584,
        0.956,
        "B",
        "Contribution to the overall gain",
        "WanderEEG minus Base   ·   Weighted change in percentage points",
    )
    a = forest([0.194, 0.554, 0.249, 0.318], [45, 50, 55, 60, 65, 70], (44, 72), 50)
    b = forest([0.682, 0.554, 0.226, 0.318], [0, 1, 2, 3], (-0.13, 3.6), 0)
    for ax in (a, b):
        ax.set_ylim(-0.49, 4.56)
        ax.axhspan(-0.46, 0.46, color="#E7F3F1", zorder=-6)
    labs = ["Different tasks", "Different people", "Different visits", "Same context", "Overall"]
    aa = pairs[pairs.model == "Base"].sort_values("layer")
    bb = pairs[pairs.model == "WanderEEG"].sort_values("layer")
    label(a, 1.07, 4.85, "Base", cool, True, ha="center", fs=9.4)
    label(a, 1.32, 4.85, "WanderEEG", teal, True, ha="center", fs=9.4)
    label(b, -0.175, 4.85, "Pair share", muted, True, ha="center", fs=9.4)
    label(b, 1.20, 4.85, "Gain", muted, True, ha="right", fs=9.4)
    for j, (u, v) in enumerate(zip(aa.itertuples(), bb.itertuples())):
        y = 4 - j
        label(a, -0.71, y, labs[j], ink, j == 4, fs=10.45)
        for r, off, col, m, xc in [(u, 0.135, cool, "s", 1.07), (v, -0.135, teal, "o", 1.32)]:
            dot(a, r.auc * 100, 100 * r.auc_lo, 100 * r.auc_hi, y + off, col, m)
            label(a, xc, y, f"{r.auc*100:.2f}", col, j == 4, "center", 10.15)
        label(b, -0.175, y, f"{100*v.weight:.2f}%", muted, j == 4, "center", 10.15)
        b.barh(y, 100 * v.contribution, color=ink if j == 4 else teal, height=0.44, zorder=1, alpha=0.80)
        b.plot([100 * v.contribution_lo, 100 * v.contribution_hi], [y, y], color=ink, lw=1.45)
        b.scatter(100 * v.contribution, y, s=30, color="white", edgecolor=ink, zorder=3, lw=1.25)
        label(b, 1.20, y, f"{100*v.contribution:+.3f}", ink, j == 4, "right", 10.45)
    rule(0.493)
    tag(0.016, 0.441, "C", "Association with reported mind wandering", "Odds ratio per 1 SD   ·   Log scale")
    tag(
        0.584,
        0.441,
        "D",
        "Within-context change by participant",
        "AUROC change in percentage points   ·   30 participants",
    )
    c = forest([0.121, 0.118, 0.371, 0.233], [], (0.835, 1.745), 1)
    c.set_xscale("log")
    c.xaxis.set_major_locator(FixedLocator([0.9, 1, 1.2, 1.4, 1.6]))
    c.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    c.xaxis.set_minor_formatter(NullFormatter())
    c.tick_params(which="minor", length=0)
    c.set_ylim(-0.55, 2.55)
    c.axhspan(-0.45, 0.45, color="#E7F3F1", zorder=-6)
    for j, mod in enumerate(["META", "Base", "WanderEEG"]):
        label(c, -0.28, 2 - j, mod, ink, j == 2, fs=10.45)
        for fam, term, dy, col, mk in [
            ("mixed", "between", 0.22, ink, "s"),
            ("mixed", "within", 0, teal, "o"),
            ("conditional", "within", -0.22, rust, "D"),
        ]:
            row = odds[(odds.family == fam) & (odds.term == term) & (odds.model == mod)].iloc[0]
            dot(c, row.or_component_sd, row.or_component_sd_lo, row.or_component_sd_hi, 2 - j + dy, col, mk)
    for x, lab, col, mk in [
        (0.021, "Between contexts", ink, "s"),
        (0.193, "Within context", teal, "o"),
        (0.345, "Adjusted within", rust, "D"),
    ]:
        f.add_artist(Line2D([x], [0.378], transform=f.transFigure, marker=mk, color=col, ms=5.2))
        f.text(x + 0.011, 0.378, lab, va="center", fontsize=9.6, color=col)
    d = f.add_axes([0.624, 0.118, 0.355, 0.233])
    dif = np.sort((by_person["WanderEEG"] - by_person.Base).to_numpy() * 100)
    d.axhline(0, color="#728598", lw=0.9, zorder=1)
    d.bar(np.arange(len(dif)), dif, width=0.78, color=np.where(dif > 0, teal, rust), zorder=2)
    d.set(ylim=(-8.65, 8.65), xlim=(-1, 30), xticks=[], yticks=[-8, -4, 0, 4, 8])
    d.tick_params(length=0, pad=6, labelsize=9.4)
    d.grid(axis="y", color="#E4EDEF", lw=0.75)
    d.set_axisbelow(True)
    d.set_xlabel("Participants ordered by change", labelpad=6, fontsize=9.6)
    d.text(
        0.02,
        0.91,
        f"{sum(dif<0)} lower",
        color=rust,
        weight="bold",
        transform=d.transAxes,
        va="top",
        fontsize=11,
    )
    d.text(
        0.98,
        0.09,
        f"{sum(dif>0)} higher",
        color=teal,
        weight="bold",
        transform=d.transAxes,
        ha="right",
        fontsize=11,
    )
    rule(0.062)
    f.text(
        0.016,
        0.023,
        "Same context = same participant, visit and task.   Intervals show 95% uncertainty clustered by participant.",
        color=muted,
        fontsize=9.6,
    )
    for ext in ("pdf", "png"):
        f.savefig(OUT / f"figure2.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.065)
    plt.close(f)


def main():
    a = blocks()
    with np.load(SCORES, allow_pickle=False) as f:
        assert np.array_equal(f["trials"], a["links"])
        models = f["models"].astype(str).tolist()
        kinds = f["kinds"].astype(str).tolist()
        scores = f["scores"].astype(float)
    assert scores.shape == (5145, 12) and len(models) == len(kinds) == 12 and np.isfinite(scores).all()
    params = dict(
        score_sha256=hashlib.sha256(SCORES.read_bytes()).hexdigest(),
        models=models,
        kinds=kinds,
        seed=SEED,
        bootstrap=B,
        people=30,
        windows=len(scores),
        reports=len(a["r"]),
        double_window_reports=int(a["r"][:, 7].sum()),
        positive_reports=int(a["y"][a["m"][:, 0]].sum()),
        signatures=np.unique(a["r"][:, 7:], axis=0).tolist(),
        tiers=LABELS,
    )
    (OUT / "settings.json").write_text(json.dumps(params, indent=2), encoding="utf8")
    pairs, person = pair_results(a["links"], models, scores, models.index("Base"))
    odds = report_results(a, models, scores, kinds)
    figure(pairs, person, odds)


if __name__ == "__main__":

    if "--plot" in sys.argv:
        t = pd.read_csv(OUT / "pair_auc.csv")
        figure(
            t[t["subset"] == "all"], pd.read_csv(OUT / "person_auc.csv"), pd.read_csv(OUT / "report_odds.csv")
        )
    else:
        main()
