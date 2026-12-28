"""Fold-specific corrections for visual search and sustained attention."""

from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.signal import periodogram
from scipy.special import expit, logit

from . import geometry
from .complexity import measure
from .dynamics import refine
from .refinement import refine_tasks
from .responses import (
    adjust_spatial_response,
    adjust_visit_score,
    combine_edges,
    details,
    edge_time,
    project_covariance,
    project_rank_conflict,
    project_rank_shift,
    project_reliability,
    project_response_template,
    project_spatial_response,
    project_visit_score,
    remap,
)
from .transport import normalize, transfer


def calibration():
    weights = {}
    with np.load(Path(__file__).with_name("calibration.npz"), allow_pickle=False) as f:
        for key in f.files:
            module, name = key.split("/")
            weights.setdefault(module, {})[name] = f[key]
    return weights


def correct(x, design, names, p, cache, native, offsets, native_pool_gap, bank):
    """Apply each source pair only outside its training folds. Average four source pools."""
    params = calibration()
    cols = [0, 1, 2, 9]

    fitted = params["alpha_moment"]
    new = params["transport"]
    signed = params["phase_lag"]
    prior_phase_density = params["phase_density"]
    gate_evoked_phase = params["evoked_phase"]
    next_model = params["phase_influence"]
    added = params["log_power"]
    extra = np.zeros(len(x))
    cross_idx = [names.index(s) for s in ("F3", "Fz", "F4", "P3", "Pz", "P4")]
    t = np.arange(360)
    basis = (np.sin(np.pi * t / 359) ** 2)[:, None] * np.exp(
        (-2j * np.pi / 360) * t[:, None] * np.arange(6, 12)
    )
    feats = np.zeros((len(x), 96))
    for rec in np.unique(design[:, cols], axis=0):
        if rec[2] != 1:
            continue
        mask = (design[:, cols] == rec).all(1)
        freq, density = periodogram(
            x[mask].astype(float),
            fs=256,
            window=np.hanning(360),
            detrend="constant",
            scaling="density",
            axis=-1,
        )
        bags = np.hstack(
            [
                density[..., (freq >= lo) & (freq <= hi)].sum(-1) * freq[1]
                for lo, hi in [(4, 8), (8.5, 12), (13, 30)]
            ]
        )
        vals = np.log(np.maximum(bags, 1e-30))
        feats[mask] = vals - vals.mean(0)
    update = np.zeros(len(x))
    fold = design[:, 9]
    ch = [names.index(s) for s in ("P3", "Pz", "P4")]
    inc = np.zeros(len(x))
    key = lambda h: "".join(map(str, h))
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 1:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        a = x[mask][:, ch, 103:199].astype(float)
        a -= a.mean(-1, keepdims=True)
        c = (a * np.hanning(96)) @ np.exp(-2j * np.pi * 2 * np.arange(96) / 96)
        qs = []
        for b in c.T:
            u = b[abs(b) > 0] / abs(b[abs(b) > 0])
            m = len(u)
            A = (u[:, None] * u.conj()).real
            np.fill_diagonal(A, 0.0)
            qs.append(
                (A.sum() ** 2 - 4 * (A.sum(1) ** 2).sum() + 2 * (A * A).sum())
                / (m * (m - 1) * (m - 2) * (m - 3))
            )
        v = np.array([np.mean(qs), 1])
        X = x[mask][:, cross_idx].astype(float)
        coeff = (X - X.mean(-1, keepdims=True)) @ basis
        z = coeff - coeff.mean(0)
        i, j = np.triu_indices(len(X), 1)
        pairs = coeff[i] - coeff[j]

        def lag(u):
            return (u[:, :3, None, :] * u[:, None, 3:, :].conj()).imag

        den = abs(lag(pairs)).sum(0)
        num = len(X) * lag(z).sum(0)
        rel = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        feat_phase_lag = np.array([rel.mean(), 1.0])
        Xtest = normalize(feats[mask])

        def score(k):
            donors = []
            for ix, b, h in bank[k]:
                if not np.isin(fold[ix], list(map(int, k))).all() or np.any(fold[ix] == f):
                    raise ValueError("Fold overlap in transport")
                donors.append(transfer(Xtest, normalize(feats[ix]), b, h))
            assert len(donors) == 24
            scale = new["scale" + k]
            power = np.mean(donors, axis=0) / scale if scale > 1.0e-14 else np.zeros(mask.sum())
            Z = np.c_[offsets[k][mask], power]
            Z = (Z - Z.mean(0)) / new["scaleX" + k]
            mu, sd = new["qstats" + k]
            return (Z * ((v[0] - mu) / sd) - Z @ new["A" + k]) @ new["coef" + k]

        routes = {key(t): score(key(t)) for t in combinations([i for i in range(5) if i != f], 2)}
        for S in combinations([i for i in range(5) if i != f], 3):
            inc[mask] += (
                fitted["slope" + key(S)]
                * np.mean([v @ fitted["weight" + key(xy)] for xy in combinations(S, 2)])
                / 4
            )
            update[mask] += (
                new["slope" + key(S)] * np.mean([routes[key(xy)] for xy in combinations(S, 2)], axis=0) / 4
            )
            extra[mask] += (
                signed["slope" + key(S)]
                * np.mean([feat_phase_lag @ signed["weight" + key(xy)] for xy in combinations(S, 2)])
                / 4
            )
    delta = np.zeros(len(x))
    t = np.arange(96)
    harmonic = (np.sin(np.pi * t / 95) ** 2) * np.exp((-2j * np.pi / 96) * t * 4)
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 1:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        eeg = x[mask][:, ch, 103:199].astype(float)
        z = (eeg - eeg.mean(-1, keepdims=True)) @ harmonic
        u = np.divide(z, abs(z), out=np.zeros_like(z), where=abs(z) > 0)
        i, j = np.triu_indices(len(u), 1)
        rho = float((u[i] * u[j].conj()).real.mean())

        def pseudo(k):
            m = prior_phase_density["centers" + k]
            v = prior_phase_density["variance" + k]
            d = (rho - m) ** 2
            d -= d.min()
            g = np.exp(-d / (3 * v)) if v > 0 else (d == 0).astype(float)
            return np.array([np.average(m, weights=g), 1.0]) @ prior_phase_density["weight" + k]

        for S in combinations([j for j in range(5) if j != f], 3):
            delta[mask] += (
                prior_phase_density["slope" + key(S)]
                * np.mean([pseudo(key(k)) for k in combinations(S, 2)])
                / 4
            )
    delta_evoked_phase = np.zeros(len(x))
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 0:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        raw = x[mask].astype(float)
        ev = raw[:, :, 103:359].reshape(len(raw), 32, 16, 16).mean(3).reshape(len(raw), -1)
        ev -= ev.mean(0)
        frag = raw[:, ch, 103:199]
        z = (frag - frag.mean(-1, keepdims=True)) @ harmonic
        u = np.divide(z, abs(z), out=np.zeros_like(z), where=abs(z) > 0)

        def score_evoked_phase(k):
            wgt = expit(2 * (ev @ gate_evoked_phase["event" + k]))
            zu = u * wgt[:, None]
            den = wgt.sum() ** 2 - wgt @ wgt
            P = float(((abs(zu.sum(0)) ** 2 - (abs(zu) ** 2).sum(0)) / den).mean()) if den > 0 else 0.0
            return np.array([P, 1.0]) @ gate_evoked_phase["weight" + k]

        for S in combinations([j for j in range(5) if j != f], 3):
            delta_evoked_phase[mask] += (
                gate_evoked_phase["slope" + key(S)]
                * np.mean([score_evoked_phase(key(k)) for k in combinations(S, 2)])
                / 4
            )
    next_delta = np.zeros(len(x))
    from scipy.special import erf

    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 0:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        raw = x[mask].astype(float)
        ev = raw[:, :, 103:359].reshape(len(raw), 32, 16, 16).mean(3).reshape(len(raw), -1)
        ev -= ev.mean(0)
        frag = raw[:, ch, 103:199]
        z = (frag - frag.mean(-1, keepdims=True)) @ harmonic
        u = np.divide(z, abs(z), out=np.zeros_like(z), where=abs(z) > 0)
        C = (u @ u.conj().T).real / 3
        np.fill_diagonal(C, 0)

        def score_phase_influence(k):
            ev_score = ev @ next_model["event" + k]

            def pair(exclude):
                sel = np.arange(len(u)) != exclude
                wgt = expit(2 * (ev_score - ev_score[sel].mean())) * sel
                den = wgt.sum() ** 2 - wgt @ wgt
                return wgt @ C @ wgt / den if den > 0 else 0.0

            F = pair(-1)
            v = (len(u) - 1) * np.var([pair(i) for i in range(len(u))])
            dif = F - next_model["mu" + k]
            val = erf(dif / np.sqrt(2 * v)) if v > 0 else np.sign(dif)
            return np.array([val, 1.0]) @ next_model["weight" + k]

        routes = {
            key(k): score_phase_influence(key(k)) for k in combinations([i for i in range(5) if i != f], 2)
        }
        for S in combinations([j for j in range(5) if j != f], 3):
            next_delta[mask] += (
                next_model["slope" + key(S)] * np.mean([routes[key(k)] for k in combinations(S, 2)]) / 4
            )
    added_delta = np.zeros(len(x))
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 0:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        buf = x[mask].astype(float)
        taper = np.sin(np.pi * np.arange(360) / 359) ** 2
        power = abs(np.fft.rfft((buf - buf.mean(-1, keepdims=True)) * taper, axis=-1)) ** 2 * (
            2 / (360 * (taper @ taper))
        )
        grid = np.fft.rfftfreq(360, d=1 / 256)
        raw = np.log(
            np.maximum(
                np.hstack(
                    [
                        power[..., (grid >= lo) & (grid <= hi)].sum(-1)
                        for lo, hi in [(4, 8), (8.5, 12), (13, 30)]
                    ]
                ),
                1.0e-30,
            )
        )
        raw -= raw.mean(0)
        routes = {
            key(k): raw @ added["weight" + key(k)] for k in combinations([i for i in range(5) if i != f], 2)
        }
        for S in combinations([j for j in range(5) if j != f], 3):
            added_delta[mask] += (
                added["slope" + key(S)] * np.mean([routes[key(k)] for k in combinations(S, 2)], axis=0) / 4
            )
    parent = logit(p) + inc + update + extra + delta + delta_evoked_phase + next_delta + added_delta
    rank_complexity = params["complexity"]
    shift_complexity = np.zeros(len(x))
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 0:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        stat = measure(x[mask])
        d = stat["lz"].mean(1) - stat["null"].mean((0, 2))
        d = np.add.accumulate(d)[-1] / len(d)

        def rank_score(k):
            samples = rank_complexity["ref" + k]
            scale = float(rank_complexity["rms" + k])
            return np.sign(d - samples).mean() / scale if scale else 0.0

        for S in combinations([j for j in range(5) if j != f], 3):
            shift_complexity[mask] += (
                rank_complexity["slope" + key(S)]
                * np.mean([rank_score(key(k)) for k in combinations(S, 2)])
                / 4
            )
    base_complexity = parent + shift_complexity
    from scipy.optimize import nnls

    frozen_joint_order = params["joint_order"]

    def predict_joint_order(sample, xy):
        features = xy[:, :2]
        v = xy[:, 2]
        sign = np.where((features - features.mean(0)).T @ (v - v.mean()) >= 0, 1.0, -1.0)
        a = np.vstack((features, sample)) * sign
        # Keep only cover relations; transitive inequalities follow automatically.
        prior = (a[:, None, :] <= a[None, :, :]).all(2)
        np.fill_diagonal(prior, False)
        assert not (prior & prior.T).any()
        u, w = np.where(prior & ~(prior @ prior))
        D = np.eye(len(a))[u] - np.eye(len(a))[w]

        def endpoint(val):
            y = np.r_[v, val]
            coef, _ = nnls(D.T, y, maxiter=4000)
            fit = y - D.T @ coef
            assert np.all((fit[:, None] - fit[None, :])[prior] <= 1e-8)
            return fit[-1]

        lo, hi = endpoint(0.0), endpoint(1.0)
        return np.log(hi) - np.log1p(-lo) - logit(v.mean())

    shift_joint_order = np.zeros(len(x))
    by_visit = {}
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 1:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        a = geometry.concentration(geometry.feature(x[mask], names))
        c = geometry.covariance(x[mask, :, 103:359].astype(float))
        b = geometry.statistic(geometry.scale(c))[2]
        avail = [j for j in range(5) if j != f]
        routes_joint_order = {
            q: predict_joint_order([a, b], frozen_joint_order["xy" + key(q)])
            for q in combinations(avail, 2)
        }
        by_visit[(person, visit)] = routes_joint_order
        for S in combinations(avail, 3):
            shift_joint_order[mask] += (
                frozen_joint_order["slope" + key(S)]
                * np.mean([routes_joint_order[q] for q in combinations(S, 2)])
                / 4
            )
    base_joint_order = base_complexity + shift_joint_order
    frozen_power_residual = params["power_residual"]
    fitted = params["variance_order"]
    fit_order_mix = params["order_mix"]
    fit_temporal_power = params["temporal_power"]
    fit_dispersion = params["dispersion"]
    fitNew = params["distribution"]
    deltaNew = np.zeros(len(x))
    delta_dispersion = np.zeros(len(x))
    delta_temporal_power = np.zeros(len(x))
    increment = np.zeros(len(x))
    shift = np.zeros(len(x))
    from scipy.optimize import isotonic_regression

    def eval_axis(ts, k):
        signal = ts[0] - frozen_power_residual["b" + k] * ts[1]
        v = np.var(signal, axis=1, ddof=1)
        value = np.log(v[0] + (v[1] + v[2]) / 2) - fitted["beta" + k] * np.log(v[0])
        pred_x, pred_y = fitted["xy" + k].T
        orientation = 1 if np.cov(pred_x, pred_y)[0, 1] >= 0 else -1
        ux, idx, count = np.unique(
            orientation * np.r_[pred_x, value], return_inverse=True, return_counts=True
        )

        def endpoint(extra):
            sums = np.bincount(idx, np.r_[pred_y, extra])
            return isotonic_regression(sums / count, weights=count).x[idx[-1]]

        lo, hi = endpoint(0), endpoint(1)
        return logit(hi / (1 + hi - lo)) - logit(pred_y.mean())

    shift_power_residual = np.zeros(len(x))
    group = "P3 Pz P4".split()
    other = [s for s in names if s not in group + "O1 Oz O2".split()]
    assert len(other) == 26
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 1:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        series = []

        def average_power(channels):
            y = x[mask][:, [names.index(c) for c in channels]].astype(np.float64)
            t = []
            for start0 in (7, 103, 263):
                a = y[:, :, start0 : start0 + 96]
                z = np.fft.rfft(a - a.mean(-1, keepdims=True), axis=-1)[..., 4]
                pwr = np.log(np.mean(np.square(abs(z)), axis=1))
                t.append(pwr - pwr.mean())
            series.append(np.stack(t))
            return np.mean(t, axis=0)

        P = average_power(group)
        R = average_power(other)
        onset_raw = x[mask][:, [names.index(c) for c in group], 103:199].astype(float)
        zphase = np.fft.rfft(onset_raw - onset_raw.mean(-1, keepdims=True), axis=-1)[..., 4]
        spatial = 1 - np.abs(np.mean(zphase / np.abs(zphase), axis=1)) ** 2
        late_raw = x[mask][:, [names.index(c) for c in group], 263:359].astype(float)
        lz = np.fft.rfft(late_raw - late_raw.mean(-1, keepdims=True), axis=-1)[..., 4]
        last = 1 - np.abs(np.mean(lz / np.abs(lz), axis=1)) ** 2

        def route_dispersion(q):
            k = key(q)
            U = series[0] - frozen_power_residual["b" + k] * series[1]

            def standard(u):
                return (u - u.mean()) / u.std()

            def seg(t, disp):
                a, b = standard(np.log1p(np.minimum(U[t], 0.0) ** 2 / np.mean(U[0] ** 2))), standard(disp)
                r = np.mean(a * b)
                return r, np.mean((a * b - 0.5 * r * (a * a + b * b)) ** 2)

            r1, w1 = seg(1, spatial)
            r2, w2 = seg(2, last)
            value = (r1 - r2) / np.sqrt(w1 + w2) - fit_dispersion["coeff" + k][0]
            tx, ty = fit_dispersion["xy" + k].T
            sg = 1 if np.cov(tx, ty)[0, 1] >= 0 else -1
            u, idx, n = np.unique(sg * np.r_[tx, value], return_inverse=True, return_counts=True)

            def ep(a):
                obs = np.bincount(idx, np.r_[ty, a])
                return isotonic_regression(obs / n, weights=n).x[idx[-1]]

            lo, hi = ep(0), ep(1)
            return logit(hi / (1 + hi - lo)) - logit(ty.mean())

        def route_temporal_power(q):
            k = key(q)
            U = series[0] - frozen_power_residual["b" + k] * series[1]
            energy = np.minimum(U[1:], 0.0) ** 2
            mass = energy.sum(axis=0)
            scaled = np.log1p(mass / (2 * np.mean(U[0] ** 2)))
            early = scaled * np.divide(energy[0], mass, out=np.zeros_like(mass), where=mass > 0)
            early -= np.mean(early)
            interaction = early * (spatial - spatial.mean())
            return np.c_[early, interaction - interaction.mean()] @ fit_temporal_power["weight" + k]

        avail = [j for j in range(5) if j != f]

        def route_power_residual(q):
            k = key(q)
            return np.c_[R, P - frozen_power_residual["b" + k] * R] @ frozen_power_residual["weight" + k]

        scores = {q: eval_axis(series, key(q)) for q in combinations(avail, 2)}

        def supported(q):
            new = route_dispersion(q)
            previous = by_visit[(person, visit)][q] + scores[q]
            return new if new * previous > 0 else 0.0

        eeg = x[mask].astype(float)

        def band(t):
            sig = eeg[:, :, t : t + 96]
            return np.log(abs(np.fft.rfft(sig - sig.mean(-1, keepdims=True), axis=-1)[:, :, 1:12]) ** 2)

        raw = np.concatenate([band(t) for t in (7, 103, 263)], axis=1).transpose(0, 2, 1)
        ff = np.log(np.arange(1, 12))
        ff -= ff.mean()
        proj = np.eye(11)[3] - 1 / 11 - ff[3] * ff / (ff @ ff)
        val = np.einsum("j,ijk->ik", proj, raw).reshape(len(raw), 3, 32).mean(-1)
        stdz = (val - val.mean(0)) / np.maximum(val.std(0), 1e-12)
        cdf = (stdz[:, :, None] < np.array([-1.0, 0.0, 1.0])).mean(1)

        def routeNew(pair):
            k = key(pair)
            par = fitNew["coef" + k]
            score = np.clip(par[3] + (cdf.mean(0) - par[:3]) @ par[4:], 0, 1) - par[3]
            support = (cdf - cdf.mean(0)) @ fitNew["local" + k]
            scaled = support / max(np.sqrt(np.mean(support**2)), 1e-12)
            visit = score * expit(np.sign(score) * scaled).mean()
            local = expit(scaled)
            return visit, local - local.mean()

        predNew = {q: routeNew(q) for q in combinations(avail, 2)}
        pred_dispersion = {q: supported(q) for q in combinations(avail, 2)}
        pred_temporal_power = {q: route_temporal_power(q) for q in combinations(avail, 2)}
        pred_power_residual = {q: route_power_residual(q) for q in combinations(avail, 2)}
        for S in combinations(avail, 3):
            k = key(S)
            routes = tuple(combinations(S, 2))
            r = by_visit[(person, visit)]
            baseline = frozen_joint_order["slope" + k] * np.mean([r[q] for q in routes]) + fitted[
                "slope" + k
            ] * np.mean([scores[q] for q in routes])

            def mix(q):
                g = fit_order_mix["g" + key(q)]
                return 2 * (g * r[q] + (1 - g) * scores[q])

            combined = (
                fit_order_mix["slope" + k] * np.mean([mix(q) for q in routes])
                + fit_order_mix["intercept" + k]
            )
            deltaNew[mask] += (
                fitNew["visit" + k] * np.mean([predNew[q][0] for q in routes])
                + fitNew["window" + k] * np.mean([predNew[q][1] for q in routes], axis=0)
            ) / 4
            delta_dispersion[mask] += (
                fit_dispersion["slope" + k] * np.mean([pred_dispersion[q] for q in routes]) / 4
            )
            delta_temporal_power[mask] += (
                fit_temporal_power["slope" + k]
                * np.mean([pred_temporal_power[q] for q in routes], axis=0)
                / 4
            )
            increment[mask] += fit_order_mix["mix" + k] * (combined - baseline) / 4
            shift[mask] += fitted["slope" + key(S)] * np.mean([scores[q] for q in combinations(S, 2)]) / 4
            shift_power_residual[mask] += (
                frozen_power_residual["slope" + key(S)]
                * np.mean([pred_power_residual[q] for q in combinations(S, 2)], axis=0)
                / 4
            )
    fitS = params["spectrum_axis"]
    fit_late_response = params["late_response"]
    current = params["median_support"]
    hold = params["disagreement"]
    local_weights = params["band_balance"]
    mix_weights = params["edge_energy"]
    trial = params["edge_shape"]
    addition = np.zeros(len(x))
    mix_inc = np.zeros(len(x))
    local_inc = np.zeros(len(x))
    residual_pool = np.zeros(len(x))

    added = np.zeros(len(x))
    delta_late_response = np.zeros(len(x))
    deltaS = np.zeros(len(x))
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 0:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        avail = [j for j in range(5) if j != f]
        eeg = x[mask].astype(float)

        def band(t):
            sig = eeg[:, :, t : t + 96]
            return np.log(abs(np.fft.rfft(sig - sig.mean(-1, keepdims=True), axis=-1)[:, :, 1:12]) ** 2)

        raw = np.concatenate([band(t) for t in (7, 103, 263)], axis=1).transpose(0, 2, 1)
        ff = np.log(np.arange(1, 12))
        ff -= ff.mean()
        proj = np.eye(11)[3] - 1 / 11 - ff[3] * ff / (ff @ ff)
        ch = np.einsum("j,ijk->ik", proj, raw).reshape(len(raw), 3, 32)
        val = ch.mean(-1)
        ch = (ch - ch.mean(0)) / np.maximum(ch.std(0), 1e-12)

        def area(names3):
            vals = ch[:, :, [names.index(s) for s in names3]]
            return 0.5 + np.clip(vals, -1.5, 1.5).mean(2) / 3.0

        u, v, t = (area(("F3", "Fz", "F4")) - area(("P3", "Pz", "P4"))).T
        value = np.median(np.stack((np.zeros_like(u), v - u, t - u)), axis=0)
        value = expit((value - value.mean()) / max(value.std(), 1.0e-12))
        value -= value.mean()
        obs = np.median(np.stack([u, v, t]), axis=0) - u
        evidence = {}

        def orthogonal(pair):
            lo, wlo, hi, whi = current["support" + key(pair)]
            expectation = np.maximum(lo - u[:, None], 0) @ wlo - np.maximum(u[:, None] - hi, 0) @ whi
            h = obs - expectation
            h = expit((h - h.mean()) / max(h.std(), 1e-12))
            h = h - h.mean()
            evidence[pair] = h
            return h - value * np.mean(h * value) / max(np.mean(value**2), 1.0e-14)

        extra = {q: orthogonal(q) for q in combinations(avail, 2)}
        late = (ch[:, :, :, None] < np.array([-1.0, 0.0, 1.0])).mean((1, 2))
        stdz = (val - val.mean(0)) / np.maximum(val.std(0), 1e-12)
        cdf = (stdz[:, :, None] < np.array([-1.0, 0.0, 1.0])).mean(1)

        def routeNew(pair):
            k = key(pair)
            pa = fitS["axis" + k]
            par = fitS["coef" + k]
            score = np.clip(par[3] + (cdf.mean(0) - par[:3]) @ par[4:], 0, 1) - par[3]
            support = (cdf - cdf.mean(0)) @ fitS["local" + k]
            scaled = support / max(np.sqrt(np.mean(support**2)), 1e-12)
            visit = score * expit(np.sign(score) * scaled).mean()
            local = expit(scaled)
            va = np.clip(pa[3] + (cdf.mean(0) - pa[:3]) @ pa[4:], 0, 1) - pa[3]
            win = local - local.mean()
            t = late @ fitS["local" + k]
            t = t - t.mean()
            t = t - win * np.mean(t * win) / max(np.mean(win**2), 1e-14)
            t = expit(t / max(np.sqrt(np.mean(t * t)), 1.0e-12))
            return va * expit(np.sign(va) * scaled).mean(), visit, win, t - t.mean()

        predNew = {q: routeNew(q) for q in combinations(avail, 2)}
        for S in combinations(avail, 3):
            k = key(S)
            routes = tuple(combinations(S, 2))
            a, b = np.mean([predNew[q][:2] for q in routes], axis=0)
            mix = fitS["mix" + k]
            added[mask] += current["newwindow" + k] * np.mean([extra[q] for q in routes], axis=0) / 4
            delta_late_response[mask] += fit_late_response["newwindow" + k] * value / 4
            updateS = (1 - mix) * fitS["opposite" + k] * a + mix * (
                fitS["positive" + k] * max(0, b) + fitS["negative" + k] * min(0, b)
            )
            deltaS[mask] += (
                fitS["bias" + k]
                + updateS
                + fitS["window" + k] * np.mean([predNew[q][2] for q in routes], axis=0)
                + fitS["newwindow" + k] * np.mean([predNew[q][3] for q in routes], axis=0)
            ) / 4
        base = (
            base_joint_order
            + shift_power_residual
            + shift
            + increment
            + delta_temporal_power
            + delta_dispersion
            + deltaNew
            + deltaS
            + delta_late_response
            + added
        )[mask]
        for S in combinations(avail, 3):
            k = key(S)
            beta = hold["slope" + k]

            signal = x[mask][:, [[14, 11, 7, 3], [15, 12, 31, 30], [16, 18, 22, 26]], 103:359].astype(float)
            v = np.stack(
                [
                    np.log(
                        (
                            2
                            * abs(
                                np.fft.rfft(
                                    (y - y.mean(-1, keepdims=True)) * np.hanning(128), n=256, axis=-1
                                )[:, :, :, 8:13]
                            )
                            ** 2
                        ).sum((2, 3))
                    ).mean(1)
                    for y in [
                        signal[:, :, :2, t : t + 128] - signal[:, :, 2:, t : t + 128] for t in [0, 64, 128]
                    ]
                ],
                1,
            ).mean(1, keepdims=True)
            rows = []
            spectra = []
            for t0 in (0, 64, 128):
                y = signal[:, :, :2, t0 : t0 + 128] - signal[:, :, 2:, t0 : t0 + 128]
                hanning = np.hanning(128)
                freq = np.fft.rfft(hanning * (y - y.mean(-1, keepdims=True)), n=256, axis=-1)
                spectra.append(2 * (abs(freq[..., 8:13]) ** 2).sum(2))
                rows.append(np.log(2 * (abs(freq[..., 8:13]) ** 2).sum((2, 3))))
            T = np.stack(rows, 1).mean(2)
            T = T - T.mean(0)

            def conditional(pair):
                j = key(pair)
                val = T[:, 1:].mean(1) - local_weights["reg" + j] * T[:, 0]
                return val / max(val.std(), 1e-12) * local_weights["main" + j][0]

            contrast = np.mean([conditional(q) for q in combinations(S, 2)], 0)
            local_inc[mask] += local_weights["slope" + k] * contrast / 4
            y = signal[:, :, :2] - signal[:, :, 2:]
            power = 2 * (
                abs(np.fft.rfft((y - y.mean(-1, keepdims=True)) * np.hanning(256), axis=-1)[..., 8:13]) ** 2
            ).sum(2)
            mass = (power / power.sum(2, keepdims=True)).mean(1)
            flat = abs((mass - 0.2).cumsum(1)[:, :-1]).sum(1)
            gate = expit((flat - flat.mean()) / max(flat.std(), 1e-12))
            X = gate[:, None] * (v - v.mean(0)) / np.maximum(v.std(0), 1e-12)
            X = (X - X.mean(0)) / np.maximum(X.std(0), 1.0e-12)
            mix_inc[mask] += (
                mix_weights["slope" + k]
                * np.mean([X @ mix_weights["main" + key(q)] for q in combinations(S, 2)], 0)
                / 4
            )
            v = (v - v.mean(0)) / np.maximum(v.std(0), 1.0e-12)
            moves = []
            for q in combinations(S, 2):
                u = v @ hold["alpha" + key(q)]
                t = expit((u - u.mean()) / max(u.std(), 1.0e-12))
                f = evidence[q]
                e = t - t.mean()
                for rank in (f, e):
                    target = (rank - rank.mean()) * base.std() / max(rank.std(), 1.0e-12) + base.mean()

                    def source(k):
                        ix = design[:, 9] != k
                        return native[str(k)][mask[ix]]

                    g = 1 - np.abs(source(q[0]) - source(q[1]))
                    mean = (source(q[0]) + source(q[1])) / 2
                    diff = target - base
                    moves.append(g * diff * np.where(diff >= 0, 1 - mean, mean))
            residual_pool[mask] += beta * np.mean(moves, 0) / 4
        old = base + residual_pool[mask] + local_inc[mask] + mix_inc[mask]
        spec_edge_shape = edge_time(x[mask])
        core = combine_edges(*details(spec_edge_shape))
        series = np.log(spec_edge_shape.sum(-1))
        local = (series - series.mean(2, keepdims=True)).std(1)
        local = (local - local.mean(0)) / np.maximum(local.std(0), 1e-12)
        feature = np.c_[core, local.reshape(len(core), 2, 3).mean(2)]
        for S in combinations(avail, 3):
            coeffs = [trial["main" + key(q)] for q in combinations(S, 2)]
            z = np.mean([b[0] + feature @ b[1:] for b in coeffs], 0)
            std = (z - z.mean()) / max(z.std(), 1.0e-12)
            z = std * old.std() + old.mean()
            shift_edge_shape = remap(old, trial["slope" + key(S)] * (z - old), design[mask, :2], "main")
            centered = old + shift_edge_shape
            centered -= centered.mean()
            private = std - centered * ((std @ centered) / max(centered @ centered, 1e-12))
            addition[mask] += (
                shift_edge_shape + trial["shrink" + key(S)] * centered + trial["amp" + key(S)] * private
            ) / 4
    fit_peak_order = params["peak_order"]
    inc_peak_order = np.zeros(len(x))
    segments_distance = []
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 1:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        y = x[mask].astype(float)

        def channels(g):
            return y[:, [names.index(s) for s in g]]

        posterior = channels(group + "O1 Oz O2".split())
        grid = np.arange(257) / 2.0
        spectrum_peak_order = np.fft.rfft(
            np.hanning(360) * (posterior - posterior.mean(-1, keepdims=True)), n=512
        )
        logP = np.log((abs(spectrum_peak_order) ** 2).mean((0, 1)))
        band = (grid >= 8) & (grid <= 13)
        side = (grid >= 4) & (grid <= 30) & ~band
        trend = np.polyfit(np.log(grid[side]), logP[side], 1)
        peak = grid[band][np.argmax(logP[band] - np.polyval(trend, np.log(grid[band])))]
        wave = np.exp(-2j * np.pi * peak * np.arange(96) / 256.0)

        def magnitude(g):
            x0 = channels(g)

            def segment(t0):
                u = x0[:, :, t0 : t0 + 96]
                return np.log(np.mean(abs((u - u.mean(-1, keepdims=True)) @ wave) ** 2, 1))

            return np.stack([segment(t0) for t0 in (7, 103, 263)])

        A, B = magnitude(group), magnitude(other)
        segments_distance.append((mask, f, A.T, B.T))

        def predict_peak_order(k):
            tx, ty, coef = fit_peak_order["main" + k].T
            v = np.var(A - frozen_power_residual["b" + k] * B, axis=1, ddof=1)
            a = np.log(v[0] + v[1:].mean()) - coef[0] * np.log(v[0])
            sign = 1 if np.cov(tx, ty)[0, 1] >= 0 else -1
            _, i, n = np.unique(sign * np.r_[tx, a], return_inverse=True, return_counts=True)

            def endpoint(t):
                total = np.bincount(i, np.r_[ty, t])
                return isotonic_regression(total / n, weights=n).x[i[-1]]

            return np.log(endpoint(1.0)) - np.log1p(-endpoint(0.0)) - logit(ty.mean())

        avail = [g for g in range(5) if g != f]
        routes = {q: predict_peak_order(key(q)) for q in combinations(avail, 2)}
        for S in combinations(avail, 3):
            inc_peak_order[mask] += (
                fit_peak_order["beta" + key(S)] * np.mean([routes[q] for q in combinations(S, 2)]) / 4
            )
    # Independently reconstruct SART bandwise absolute imaginary coherency.
    fit_coherency = params["coherency"]
    inc_coherency = np.zeros(len(x))
    i, j = np.triu_indices(32, 1)
    freq = np.fft.rfftfreq(360, 1 / 256)
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 0:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        y = x[mask].astype(float)
        spec_coherency = np.fft.rfft((y - y.mean(-1, keepdims=True)) * np.hanning(360))
        bands = []
        for lo, hi in ((4, 8), (8, 13), (13, 30)):
            H = spec_coherency[:, :, (freq >= lo) & (freq < hi)]
            power = np.maximum(np.sqrt(np.sum(abs(H) ** 2, axis=2)), 1.0e-15)
            imag = H.imag @ H.real.transpose(0, 2, 1) - H.real @ H.imag.transpose(0, 2, 1)
            bands.append(abs(imag[:, i, j]) / power[:, i] / power[:, j])
        A = np.concatenate(bands, axis=1)
        A -= A.mean(0)
        avail = [g for g in range(5) if g != f]
        routes = {q: A @ fit_coherency["main" + key(q)] for q in combinations(avail, 2)}
        for S in combinations(avail, 3):
            inc_coherency[mask] += (
                fit_coherency["beta" + key(S)][0] * np.mean([routes[q] for q in combinations(S, 2)], 0) / 4
            )
    # Independent reconstruction of the background-conditioned heads and spatial shares.
    fit_spatial_share = params["spatial_share"]
    inc_spatial_share = np.zeros(len(x))
    for person, visit, task, f in np.unique(design[:, cols], axis=0):
        if task != 0:
            continue
        mask = (design[:, cols] == [person, visit, task, f]).all(1)
        y = x[mask].astype(float)
        psd = np.abs(np.fft.rfft((y - y.mean(2, keepdims=True)) * np.hanning(360))) ** 2
        bands = np.stack(
            [
                np.log(np.maximum(1e-30, psd[:, :, (freq >= lo) & (freq < hi)].mean(2)))
                for lo, hi in ((4, 8), (8, 13), (13, 30))
            ],
            axis=1,
        )
        mu = bands.mean(0)
        background = (mu - mu.mean(0)).ravel()
        b = bands - mu
        residual = b.reshape(len(b), 96)
        share = (b - b.mean(2, keepdims=True)) ** 2
        share /= np.maximum(1e-18, share.sum(2, keepdims=True))
        share = (share - share.mean(0)).reshape(len(b), 96)
        avail = [g for g in range(5) if g != f]
        routes = {}
        for q in combinations(avail, 2):
            scores = []
            for v in fit_spatial_share["main" + key(q)]:
                scores.append(residual @ ((background - v[0]) @ v[2:] + v[1]))
            scores.append(share @ fit_spatial_share["mainshare" + key(q)])
            routes[q] = np.column_stack(scores)
        for S in combinations(avail, 3):
            inc_spatial_share[mask] += (
                np.mean([routes[q] for q in combinations(S, 2)], 0) @ fit_spatial_share["beta" + key(S)] / 4
            )
    # Recompute VS source-distribution representations without any source labels.
    fit_distance = params["distance"]
    ref_power_residual = params["power_residual"]
    inc_distance = np.zeros(len(x))
    routes = {}
    folds = np.asarray([g[1] for g in segments_distance])
    assert len(folds) == 60
    for q in combinations(range(5), 2):
        k = key(q)
        train = np.isin(folds, q)
        samples = []
        local = []
        sign, sd = fit_distance["mainlocal" + k]
        for mask, _, U, V in segments_distance:
            u = U - ref_power_residual["b" + k] * V
            samples.append((u - u.mean(0))[:, 1:].ravel())
            r = u.argsort(0).argsort(0)
            r = (r - r.mean(0)) / r.std(0)
            resid = r[:, 1:] - np.outer(r[:, 0], r[:, 0] @ r[:, 1:]) / len(u)
            z = (resid / resid.std(0)) ** 2
            local.append(sign * (z.mean(1) - 1) / sd)
        # Double centering cancels the two marginal terms of the anchored distance kernel.
        K = np.array(
            [
                [-0.5 * abs(t[:, None] - samples[i][None, :]).mean() for i in np.flatnonzero(train)]
                for t in samples
            ]
        )
        K -= K[train].mean(0)
        K -= K.mean(1, keepdims=True)
        visit = K @ fit_distance["main" + k]
        out = np.zeros((len(x), 3))
        for j, (mask, _, _, _) in enumerate(segments_distance):
            out[mask, :2] = visit[j]
            out[mask, 2] = local[j]
        routes[q] = out
    for S in combinations(range(5), 3):
        m = (design[:, 2] == 1) & ~np.isin(design[:, 9], S)
        inc_distance[m] += (
            np.mean([routes[q][m] for q in combinations(S, 2)], 0) @ fit_distance["beta" + key(S)] / 4
        )
    # Fixed held-out logits from disjoint training groups, no access to target reports.
    fit_interpolation = params["interpolation"]
    inc_interpolation = np.zeros(len(x))
    models = {}
    for size in (1, 2):
        for q in combinations(range(5), size):
            h = ~np.isin(design[:, 9], q)
            v = np.full(len(x), np.nan)
            v[h] = logit(native[key(q)])
            models[q] = v
    for S in combinations(range(5), 3):
        mask = (design[:, 2] == 1) & ~np.isin(design[:, 9], S)
        for uid, visit in np.unique(design[mask, :2], axis=0):
            t = mask & (design[:, 0] == uid) & (design[:, 1] == visit)

            def local_interpolation(q):
                vals = models[q][t]
                return vals - vals.mean()

            delta = np.zeros(t.sum())
            for i, j in combinations(S, 2):
                a, b, c = local_interpolation((i,)), local_interpolation((j,)), local_interpolation((i, j))
                between = (np.minimum(a, b) <= c) & (c <= np.maximum(a, b))
                delta += np.where(between, (a + b) / 2 - c, 0.0) / 3
            inc_interpolation[t] += fit_interpolation["beta" + key(S)][0] * (delta - delta.mean()) / 4
    # Compare actual network scores to each of the four held-out smaller teachers.
    fit_pool_gap = params["pool_gap"]
    inc_pool_gap = np.zeros(len(x))
    for S in combinations(range(5), 3):
        held = ~np.isin(design[:, 9], S)
        reduced_pool_gap = np.zeros(len(x))
        reduced_pool_gap[held] = logit(cache["prior_" + key(S)].astype(float))
        mask = held & (design[:, 2] == 1)
        plus, minus = fit_pool_gap["beta" + key(S)]
        for uid, visit in np.unique(design[mask, :2], axis=0):
            t = mask & (design[:, 0] == uid) & (design[:, 1] == visit)
            diff = reduced_pool_gap[t] - native_pool_gap[t]
            diff -= diff.mean()
            inc_pool_gap[t] += np.where(diff > 0, plus, minus) * diff / 4
    # Reconstruct each network's mean channel logit independently, then center by visit.
    fit_channel_gap = params["channel_gap"]
    inc_channel_gap = np.zeros(len(x))

    def mean_prediction(S):
        valid = ~np.isin(design[:, 9], S)
        p_channel_gap = cache["held_" + key(S)][:, 1::2].astype(float)
        assert p_channel_gap.shape == (int(valid.sum()), 32)
        means = np.full(len(x), np.nan)
        means[valid] = (np.log(p_channel_gap) - np.log1p(-p_channel_gap)).mean(1)
        return means

    for f in range(5):
        src = tuple(j for j in range(5) if j != f)
        sel = (design[:, 9] == f) & (design[:, 2] == 1)
        large = mean_prediction(src)
        for S in combinations(src, 3):
            diff = mean_prediction(S) - large
            up, down = fit_channel_gap["beta" + key(S)]
            for uid, visit in np.unique(design[sel, :2], axis=0):
                t = sel & (design[:, 0] == uid) & (design[:, 1] == visit)
                local = diff[t] - diff[t].mean()
                inc_channel_gap[t] += np.where(local > 0, up, down) * local / 4
    fit_extrapolation = params["extrapolation"]
    inc_extrapolation = np.zeros(len(x))
    for S in combinations(range(5), 3):
        mask = (design[:, 2] == 1) & ~np.isin(design[:, 9], S)
        for uid, visit in np.unique(design[mask, :2], axis=0):
            t = mask & (design[:, 0] == uid) & (design[:, 1] == visit)
            delta = np.zeros(t.sum())
            for i, j in combinations(S, 2):
                a, b, c = [models[q][t] - models[q][t].mean() for q in ((i,), (j,), (i, j))]
                delta += (np.where((a - c) * (b - c) > 0, (a + b) / 2 - c, 0.0)) / 3
            inc_extrapolation[t] += float(fit_extrapolation["beta" + key(S)]) * (delta - delta.mean()) / 4
    fit_model_contrast = params["model_contrast"]
    inc_model_contrast = np.zeros(len(x))
    for S in combinations(range(5), 3):
        mask = (design[:, 2] == 0) & ~np.isin(design[:, 9], S)
        for uid, visit in np.unique(design[mask, :2], axis=0):
            t = mask & (design[:, 0] == uid) & (design[:, 1] == visit)
            delta = 0.0
            for i, j in combinations(S, 2):
                a, b, c = [models[q][t].mean() for q in ((i,), (j,), (i, j))]
                p_left, p_right, p_pair = fit_model_contrast["main" + key((i, j))]
                delta += ((a - p_left + b - p_right) / 2 - (c - p_pair)) / 3
            inc_model_contrast[t] += float(fit_model_contrast["beta" + key(S)][0]) * max(delta, 0.0) / 4
    fit_visit_score = params["visit_score"]
    routes_visit_score = project_visit_score(x, design, fit_visit_score, native)
    inc_visit_score = np.zeros(len(x))
    for S in combinations(range(5), 3):
        eligible_visit_score = (design[:, 2] == 0) & ~np.isin(design[:, 9], S)
        pred_visit_score = np.mean([routes_visit_score[q] for q in combinations(S, 2)], 0)
        inc_visit_score[eligible_visit_score] += (
            adjust_visit_score(pred_visit_score[eligible_visit_score], fit_visit_score["beta" + key(S)]) / 4
        )
    fit_spatial_response = params["spatial_response"]
    routes_spatial_response = project_spatial_response(x, design, fit_spatial_response, native)
    inc_spatial_response = np.zeros(len(x))
    for S in combinations(range(5), 3):
        eligible_spatial_response = (design[:, 2] == 0) & ~np.isin(design[:, 9], S)
        pred_spatial_response = np.mean([routes_spatial_response[q] for q in combinations(S, 2)], 0)
        inc_spatial_response[eligible_spatial_response] += (
            adjust_spatial_response(
                pred_spatial_response[eligible_spatial_response], fit_spatial_response["beta" + key(S)]
            )
            / 4
        )
    fit_covariance = params["covariance"]
    routes_covariance = project_covariance(x, design, fit_covariance, native)
    inc_covariance = np.zeros(len(x))
    for S in combinations(range(5), 3):
        mask = (design[:, 2] == 1) & ~np.isin(design[:, 9], S)
        inc_covariance[mask] += (
            float(fit_covariance["b1_" + key(S)])
            * np.mean([routes_covariance[q][mask] for q in combinations(S, 2)], 0)
            / 4
        )
    fit_response_template = params["response_template"]
    routes_response_template = project_response_template(x, design, fit_response_template, native)
    inc_response_template = np.zeros(len(x))
    for S in combinations(range(5), 3):
        mask = (design[:, 2] == 0) & ~np.isin(design[:, 9], S)
        inc_response_template[mask] += (
            float(fit_response_template["b0_" + key(S)])
            * np.mean([routes_response_template[S, j][mask] for j in S], 0)
            / 4
        )
    fit_reliability = params["reliability"]
    routes_reliability = project_reliability(x, design, fit_reliability, native)
    inc_reliability = np.zeros(len(x))
    for S in combinations(range(5), 3):
        mask = (design[:, 2] == 0) & ~np.isin(design[:, 9], S)
        inc_reliability[mask] += (
            float(fit_reliability["b0_" + key(S)])
            * np.mean([routes_reliability[S, j][mask] for j in S], 0)
            / 4
        )
    fit_rank_shift = params["rank_shift"]
    routes_rank_shift = project_rank_shift(x, design, fit_rank_shift, native, fit_reliability)
    inc_rank_shift = np.zeros(len(x))
    for S in combinations(range(5), 3):
        mask = (design[:, 2] == 0) & ~np.isin(design[:, 9], S)
        inc_rank_shift[mask] += (
            float(fit_rank_shift["b0_" + key(S)])
            * np.mean([routes_rank_shift[S, j][mask] for j in S], 0)
            / 4
        )
    fit_rank_conflict = params["rank_conflict"]
    routes_rank_conflict = project_rank_conflict(x, design, cache, fit_rank_shift)
    inc_rank_conflict = np.zeros(len(x))
    for S in combinations(range(5), 3):
        mask = (design[:, 2] == 0) & ~np.isin(design[:, 9], S)
        inc_rank_conflict[mask] += (
            float(fit_rank_conflict["b0_" + key(S)])
            * np.mean([routes_rank_conflict[S, j][mask] for j in S], 0)
            / 4
        )
    base_logit = (
        inc_rank_conflict
        + inc_rank_shift
        + inc_reliability
        + inc_response_template
        + inc_covariance
        + inc_spatial_response
        + inc_visit_score
        + inc_model_contrast
        + inc_extrapolation
        + inc_channel_gap
        + inc_pool_gap
        + inc_interpolation
        + inc_distance
        + inc_spatial_share
        + inc_coherency
        + inc_peak_order
        + base_joint_order
        + shift_power_residual
        + shift
        + increment
        + delta_temporal_power
        + delta_dispersion
        + deltaNew
        + deltaS
        + delta_late_response
        + added
        + residual_pool
        + local_inc
        + mix_inc
        + addition
    )
    logits = refine(base_logit, x, design, params["temporal"], params["dynamics"])
    return expit(refine_tasks(logits, x, design, names))
