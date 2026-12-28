"""Apply the task-specific evidence to the pooled logit, one stage at a time."""

from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtri
from scipy.stats import rankdata

from . import inhibition, visual

PAIRS = tuple(combinations(range(5), 2))
POOLS = tuple(combinations(range(5), 3))


def key(folds):
    return "".join(map(str, folds))


def groups(meta):
    for u, v in np.unique(meta[:, :2], axis=0):
        yield (meta[:, 0] == u) & (meta[:, 1] == v)


def rank_signal(base, raw, meta):
    """Scale within-recording normal scores by the reverse rank of the initial logit."""
    g = np.zeros_like(base)
    for m in groups(meta):
        n = m.sum()
        weight = (n - rankdata(base[m])) / (n - 1) if n > 1 else 0.5
        g[m] = ndtri((rankdata(raw[m]) - 0.5) / n) * weight
    return np.where(base <= 0, g, 0.0)


def residual(base, g, meta, lower):
    for m in groups(meta):
        if lower:
            m &= base <= 0
        if not m.any():
            continue
        b = base[m] - base[m].mean()
        g[m] -= g[m].mean()
        if b @ b > 1e-14:
            g[m] -= b * ((g[m] @ b) / (b @ b))
    return g


def rise(base, d):
    d = np.maximum(d, 0.0)
    return np.minimum(d, np.maximum(0.0, 2 * d - np.abs(base)))


def spatial(base, z, meta, beta, scale):
    a = rise(base, beta[0] * rank_signal(base, z[:, 0], meta))
    d = beta[1] * rank_signal(base, z[:, 1], meta)
    m = abs(base + a)
    bound = (1.0 - np.sqrt(np.finfo(float).eps)) * m
    t = m * np.tanh(np.divide(d, m, out=np.zeros_like(m), where=m > 0))
    t = np.clip(t, -bound, bound)
    t[(expit(base + (a + t)) > 0.5) != (expit(base + a) > 0.5)] = 0.0
    return a + t


def motion(base, z, meta, beta, scale):
    proposals = [beta[i] * residual(base, rank_signal(base, z[:, i], meta), meta, True) for i in (0, 1)]
    blocked = (base <= 0) & (expit(base + proposals[0]) > 0.5) & (expit(base + proposals[1]) > 0.5)
    low = np.where(blocked, 0.0, proposals[0])
    high = np.zeros_like(base)
    if scale > 0:
        for m in groups(meta):
            high[m] = 0.5 * (z[m, 2] - z[m, 2].mean()) / scale
    d = np.where(base > 0, beta[2] * residual(base, high, meta, False), low)
    crossed = (expit(base + d) > 0.5) != (expit(base) > 0.5)
    weight = np.minimum(1.0, np.divide(abs(d), abs(base), out=np.ones_like(d), where=base != 0))
    return d * np.where(crossed, 1.0, weight)


def response(base, z, meta, beta, scale):
    far = expit(base) <= 0.25
    near_step = rise(base, beta[0] * rank_signal(base, z[:, 0], meta))
    far_step = rise(base, beta[1] * rank_signal(base, z[:, 1], meta))
    aux = np.maximum(0.0, beta[1] * rank_signal(base, z[:, 2], meta))
    gap = np.maximum(0.0, -base - far_step)
    far_step += np.divide(gap * aux, gap + aux, out=np.zeros_like(gap), where=gap + aux > 0)
    if beta[2] > 0:
        previous = base + near_step
        extra = (~far) & (base <= 0) & (previous <= 0) & (previous + z[:, 3] > 0)
        near_step[extra] += z[extra, 3]
    return np.where(far, far_step, near_step)


def coverage(base, z, meta, beta, scale):
    uncertainty = 1.0 - (2 * expit(base) - 1) ** 2
    d = z[:, 0] * uncertainty * beta[0]
    if scale == 0:
        a = np.zeros_like(d)
    else:
        t = np.clip((abs(base) - abs(d)) / scale, 0.0, 1.0)
        a = d * (1 - t) ** 2 * (1 + 2 * t)
    b = z[:, 1] * beta[1]
    u = base + a
    den = abs(u) + abs(b)
    q = np.divide(abs(u), den, out=np.zeros_like(b), where=den > 0)
    step = a + b * q * q
    return np.where((expit(base + step) > 0.5) == (expit(u) > 0.5), step, a)


def pool(base, meta, params, label, columns, update):
    """Within a pool, average three pair projections before the nonlinear update."""
    change = np.zeros_like(base)
    for s in POOLS:
        m = ~np.isin(meta[:, 9], s)
        z = np.mean([columns[tuple(i for i in s if i != j)][m] for j in s], 0)
        beta = params[label + "_beta_" + key(s)]
        scale = params.get(label + "_scale_" + key(s))
        change[m] += update(base[m], z, meta[m, :3], beta, scale) / 4
    return base + change


def center(x, meta):
    out = x.copy()
    for m in groups(meta):
        out[m] -= x[m].mean(0)
    return out


def refine_tasks(base, eeg, design, names):
    """Only the participant, session, task and assigned fold enter this readout."""
    with np.load(Path(__file__).with_name("evidence.npz"), allow_pickle=False) as file:
        params = dict(file)
    result = base.copy()
    vs = design[:, 2] == 1
    sart = design[:, 2] == 0
    if not np.all(vs | sart):
        raise ValueError("Unknown task")
    regional = visual.regional_change(eeg, design)[vs]
    scalp = visual.scalp_distance(eeg, design)[vs]
    maps = visual.response_maps(eeg, design, names)
    contrasts = {}
    responses = {}
    for pair in PAIRS:
        k = key(pair)
        w = params["spatial_w_" + k]
        contrasts[pair] = np.column_stack([regional @ w[:28], scalp @ w[28:]])
        w = params["response_w_" + k]
        src = maps["erp_absolute"][list(pair)].mean(0)[vs]
        responses[pair] = np.column_stack(
            [
                maps["A_base"][vs] @ w[:32],
                maps["B_odd"][vs] @ w[32:160],
                maps["B_nullrow"][vs] @ w[288:416],
                (src @ w[416:426] + w[426] - w[427]) * 0.5,
            ]
        )
    v = pool(base[vs], design[vs], params, "spatial", contrasts, spatial)
    result[vs] = pool(v, design[vs], params, "response", responses, response)

    smoothed, reconstructed, ordinal = inhibition.local_features(eeg, design, params["neighbors"])
    task = design[sart]
    signals = eeg[sart]
    counts = center(inhibition.troughs(signals, names), task)
    a, b = inhibition.connectivity(signals, task[:, :3], names)
    movements = {}
    slow = {}
    for pair in PAIRS:
        k = key(pair)
        w = params["motion_w_" + k]
        movements[pair] = np.column_stack(
            [smoothed[sart] @ w[:96], reconstructed[sart] @ w[96:192], ordinal[sart] @ w[192:]]
        )
        w = params["coverage_w_" + k]
        gain = center((b - a) ** 2 - (b - a @ params["edge_matrix_" + k]) ** 2, task)
        slow[pair] = np.column_stack(
            [
                counts / params["trough_scale_" + k] / np.sqrt(2) @ w[:2],
                gain / params["edge_scale_" + k] @ w[2:],
            ]
        )
    u = pool(base[sart], task, params, "motion", movements, motion)
    result[sart] = pool(u, task, params, "coverage", slow, coverage)
    return result
