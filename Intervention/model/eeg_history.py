"""Frozen eeg history component. Operates on completed trials."""

import numpy as np
import pandas as pd
from protocol import CACHE, DATA
from .common import history, runs


def evidence(x, rt, w):
    n = np.linalg.norm(x, axis=1)
    v = x / n[:, None]
    logrt = np.log(rt)
    length = np.log(n) - w["lengthclock"] * logrt

    def level(start, stop, omit):
        rows = [q for q in range(start, stop) if q != omit]
        pairs = [(i, j) for i in rows for j in rows if i < j]
        dist = [
            max(1.0e-10, 1 - v[i] @ v[j]) * np.exp(-w["clock"] * abs(logrt[i] - logrt[j]))
            for i, j in pairs
        ]
        return np.log(np.median(dist)), np.median(length[rows])

    z = []
    for omit in range(-1, 8):
        change = np.subtract(level(4, 8, omit), level(0, 4, omit))
        z.append(np.clip((change - w["center_geometry"][:2]) / w["scale_geometry"][:2], -4, 4))
    z = np.array(z)
    groups = z[1:].reshape(2, 4, 2)
    noise = 0.75 * ((groups - groups.mean(axis=1, keepdims=True)) ** 2).sum((0, 1))
    smooth = z[0] ** 3 / (z[0] ** 2 + noise).clip(1.0e-12)
    within = []
    for i in range(8):
        within.append(np.median([max(1.0e-10, 1 - v[i] @ v[j]) for j in range(8) if i != j]))
    dispersion = np.median(np.log(np.maximum(within, w["floor_dispersion"])))
    return smooth @ w["coeff_main"][:2], dispersion


def history_score(d, w):
    assert d.person.nunique() == 1
    p = int(d.person.iloc[0])
    ng, axes = history(p)
    events = pd.read_csv(DATA / f"beh_{p}_sart.csv", usecols=["resp.rt", "resp.corr"])
    latency = events["resp.rt"].where(events["resp.corr"] == 1).values
    with np.load(CACHE / f"{p}.npz") as z:
        emb = z["embedding"].astype(float)
    scores = []
    previous = None
    past = []
    last_start = None
    for row, k in zip(d.itertuples(), runs(d)):
        contiguous = previous is not None and row.idx - previous.idx == 9
        one = (row.miss > 0) != (contiguous and previous.miss > 0)
        s = np.clip(w["lookup"][k] + w["behavior"][1] * one, 0.001, 0.999)
        if contiguous:
            lag = np.clip((previous.shift - w["lag_mean"]) / w["lag_sd"], -4, 4)
            s = np.clip(s + w["coef"] * lag, 0.001, 0.999)
        if row.miss == 0:
            j = row.idx
            x = axes[max(0, j - 54) : j].mean(1)[-9:][~ng[j - 9 : j]]
            a, b = x[:4], x[4:]
            diff = b.mean() - a.mean()
            leave = np.r_[b.mean() - (a.sum() - a) / 3, (b.sum() - b) / 3 - a.mean()]
            limit = np.min(np.sign(diff) * leave).clip(0, abs(diff))
            weight = limit / max(abs(diff), 1e-12)
            contrast = np.clip((diff - w["mu"][0]) / w["sd"][0], -4, 4)
            change = np.clip(s + w["coef_main"][0] * contrast, 0.001, 0.999) - s
            s += weight * change
        if row.last_err and k >= 2:
            ix = row.idx - k
            rt = latency[ix : ix + 2]
            if np.isfinite(rt).all():
                z = (np.log(rt[0] / rt[1]) - w["pos"][k][0]) / w["scale"][0]
                s = np.clip(s + w["b_main"] * np.clip(z, -4, 4), 0.001, 0.999)
        if not row.miss and not (contiguous and previous.miss):
            keep = ~ng[j - 9 : j]
            x = emb[j - 9 : j][keep]
            rt = latency[j - 9 : j][keep]
            inc, level = evidence(x, rt, w)
            s = np.clip(s + inc, 0.001, 0.999)
            value = np.clip(
                (level - w["center_dispersion"][int(k + 9 * row.last_err)]) / w["sd_dispersion"],
                -4,
                4,
            )
            if past:
                diff = value - past[-1][1]
                gap = (row.idx - past[-1][0]) // 9
                assert gap >= 1
                s = np.clip(
                    s
                    + np.clip(diff, -4, 4)
                    * (w["b_trend"] if gap == 1 else abs(w["b_trend"]) * np.sign(w["far_gap"]))
                    / gap,
                    0.001,
                    0.999,
                )
            past = (past + [(row.idx, value)])[-3:]
        if not contiguous and row.idx > 9 and row.miss == 0 and k < 8:
            ix = np.flatnonzero(~ng[row.idx - 9 : row.idx])
            rt = np.log(latency[row.idx - 9 + ix])
            values = []
            for omit in range(3, 8):
                a = np.array([i for i in range(3, 8) if i != omit])
                slope = np.median(
                    [(rt[m] - rt[i]) / (ix[m] - ix[i]) for i in a for m in a if i < m]
                )
                offset = np.median(rt[a] - slope * ix[a])
                values.append(np.median(rt[:3] - (slope * ix[:3] + offset)))
            z = np.clip((np.median(values) - w["mu_recent"][0]) / w["sd_recent"][0], -4, 4)
            s = np.clip(s + w["b_recent"][0] * z, 0.001, 0.999)
        if contiguous and not row.miss and not previous.miss and s < w["border_start"]:
            dispersion = 0.0
            for j in (row.idx - 9, row.idx):
                x = emb[j - 9 : j][~ng[j - 9 : j]]
                v = x / np.linalg.norm(x, axis=1).clip(1.0e-10)[:, None]
                dispersion += v.var(0, ddof=1).sum() / 8.0
            dev = np.clip((dispersion - w["mu_start"]) / w["sd_start"], -4, 4)
            new = s + dev * w["b_start"]
            mapped = np.clip(np.interp(new, w["grid_cdf"], w["ref_cdf"]), 0.001, 0.999)
            s = np.clip(
                min((new - w["offset_cdf"] + mapped) / 2, np.nextafter(w["border_start"], -np.inf)),
                0.001,
                0.999,
            )
        if not contiguous and row.idx > 9 and row.miss == 0 and k < 8:
            timing = np.log(latency[row.idx - 9 : row.idx][~ng[row.idx - 9 : row.idx]])
            burst = timing[0] - timing[1:3].mean() - w["pos_position"][max(k - 5, 0)][0]
            z = (burst - w["coef_position"][0][0]) / w["coef_position"][1][0]
            if last_start is None:
                room = max(w["cut_trim"] - s, 0.0)
                bump = z * w["coef_position"][2][0] / 2
                s += room * bump / max(room + abs(bump), 1.0e-12)
            else:
                level = np.clip(
                    ((last_start + z) / 2 - w["mu_response"][0]) / w["sd_response"][0], -4.0, 4.0
                )
                s = np.interp(s + level * w["beta_response"][0] / 2, *w["map_response_level"])
            s = np.clip(s, 0.001, 0.999)
            last_start = z
        if row.miss or (contiguous and previous.miss):
            j = row.idx
            start = j - (18 if contiguous else 9)
            miss = (
                start
                + np.flatnonzero((~ng[start:j]) & (events["resp.corr"].values[start:j] == 0))[-1]
            )
            q = max(0, miss - 54)
            before = latency[q:miss][~ng[q:miss]]
            before = np.log(before[np.isfinite(before)])
            after = latency[miss + 1 : j][~ng[miss + 1 : j]]
            after = after[np.isfinite(after)]
            if len(before) and len(after):
                loc = np.median(before)
                factor = w["weight_history"][0] / 2
                x = np.log(after[0]) - loc
                z = np.clip((x - w["coef_recovery"][0][0]) / w["coef_recovery"][1][0], -4.0, 4.0)
                s = np.clip(s + factor * (z * w["coef_recovery"][2][0]), 0.001, 0.999)
        if not contiguous and not row.miss:
            j = row.idx
            l = max(0, j - 63)
            past_rt = latency[l : j - 9][~ng[l : j - 9]]
            past_rt = past_rt[np.isfinite(past_rt)]
            if len(past_rt):
                ix = np.flatnonzero(~ng[j - 9 : j])
                fast = latency[j - 9 + ix] < np.median(past_rt)
                cnt = int(fast.sum())
                adj = np.diff(ix) == 1
                h = (fast[1:] & fast[:-1] & adj).sum() - adj.sum() * (cnt * (cnt - 1) / 56)
                from itertools import combinations

                counts = []
                for c in combinations(ix, cnt):
                    counts.append(int(sum(np.diff(c) == 1)))
                f = np.array(counts)
                q = np.mean([abs(sum(f > v) - sum(f < v)) / len(f) for v in counts])
                mu, sd, b = np.asarray(w["coef_decay"])[:, 0]
                s = np.clip(s + 0.5 * b * q * np.clip((h - mu) / sd, -4.0, 4.0), 0.001, 0.999)
        if 4 * len(scores) >= 3 * len(d):
            vals = np.array([row.last_err, row.go_dev, row.go_diff, row.shift, row.slope])
            mu, sd, coef = np.asarray(w["coef_entry"])[:3]
            adj = np.clip((vals - mu) / sd, -4.0, 4.0) @ coef
            before_context = s
            s = np.interp(s + 0.25 * adj, *w["map_context_main"])
        if (
            4 * len(scores) // len(d) == 2
            and contiguous
            and not row.miss
            and not previous.miss
            and w["bounds_local"][0] <= s <= w["bounds_local"][1]
        ):
            vals = np.array([row.last_err, row.go_dev, row.go_diff, row.shift, row.slope])
            mu, sd = np.asarray(w["coef_entry"])[:2]
            dz = np.clip((vals - mu) / sd, -4.0, 4.0)
            delta = np.asarray(w["beta_local"])[2:] @ dz
            mod = max(0.0, delta.min()) + min(0.0, delta.max())
            s = np.interp(s + 0.25 * mod, *w["local_local_main"])
        elif 4 * len(scores) >= 3 * len(d):
            key = "map_context_ongoing" if contiguous else "map_context_entryOnly"
            group = np.interp(before_context + 0.25 * adj, *w[key])
            s = s + w["shrink_shrink"][int(contiguous)] * (group - s)
        from scipy.interpolate import PchipInterpolator

        u, v = np.asarray(w["map_align_whole"])
        bounded = np.clip(s, u[0], u[-1])
        s = 0.5 * (s + float(PchipInterpolator(u, v)(bounded)) + (s - bounded))
        s = np.clip(s, 0.001, 0.999)
        if row.miss or (contiguous and previous.miss):
            old_restart = s
            good = events["resp.corr"].values[:miss] == 1
            anchors = np.flatnonzero(ng[:miss] & good)[-4:]
            chosen = []
            used = set()
            if len(anchors) == 4:
                for i in reversed(anchors):
                    if i < 1 or i + 1 >= miss:
                        continue
                    if all(good[ix] and not ng[ix] and ix not in used for ix in (i - 1, i + 1)):
                        chosen.append(i - 1)
                        used.update((i - 1, i + 1))
            if len(chosen) >= 3:
                mat = emb[np.r_[miss, chosen]]
                unit = mat / np.linalg.norm(mat, axis=1, keepdims=True)
                value = (unit[1:] @ unit[0]).mean()
                loc, scale, slope = np.asarray(w["coef_restart"])[:, 0]
                s = np.clip(
                    s + 0.5 * slope * np.clip((value - loc) / scale, -4.0, 4.0), 0.001, 0.999
                )
            if len(chosen) >= 3:
                s = min(s, old_restart)
            elif len(anchors) == 4:
                pool = np.flatnonzero(good & ~ng[:miss])
                if len(pool) >= 4:
                    chosen_transition = []
                    for ix in reversed(anchors):
                        pos = np.argmin(np.abs(pool - ix))
                        chosen_transition.append(pool[pos])
                        pool = np.delete(pool, pos)
                    points = emb[np.r_[miss, chosen_transition]]
                    vec = points / np.linalg.norm(points, axis=1, keepdims=True)
                    mu, sd, coef = np.asarray(w["coef_transition"])[:, 2]
                    raw = (vec[1:] @ vec[0]).mean()
                    step = 0.5 * coef * np.clip((raw - mu) / sd, -4.0, 4.0)
                    s = np.clip(old_restart + min(0.0, step), 0.001, 0.999)
        if not row.miss and not (contiguous and previous.miss) and not ng[row.idx - 1]:
            q = row.idx - 1

            def displacement(ix):
                group = np.arange((ix // 9) * 9, ix)
                before = group[(~ng[group]) & np.isfinite(latency[group])]
                if len(before) < 3:
                    return None
                sample = emb[np.r_[before[-3:], ix]]
                normed = sample / np.linalg.norm(sample, axis=1, keepdims=True)
                diff = normed[-1] - normed[:3].mean(0)
                return diff if np.linalg.norm(diff) >= 1e-8 else None

            now = displacement(q)
            if now is not None:
                hist = [[], []]
                for target in np.flatnonzero(ng[: row.idx - 9]):
                    if target == 0 or ng[target - 1] or not np.isfinite(latency[target - 1]):
                        continue
                    active = displacement(target - 1)
                    if active is not None:
                        hist[int(events["resp.corr"].values[target] == 0)].append(active)
                num = min(4, len(hist[0]), len(hist[1]))
                if num >= 2:
                    vec = np.subtract(*[np.mean(hist[label][-num:], axis=0) for label in [1, 0]])
                    mu, scale, beta = np.asarray(w["history_memory"])[:, 2]
                    s132 = s
                    change = 0.5 * beta * np.clip((vec @ now - mu) / scale, -4.0, 4.0)
                    s = s + (np.clip(s + max(0.0, change), 0.001, 0.999) - s) * num / (
                        num + w["weight_support"][0]
                    )
                    if not ng[q - 1]:
                        second = displacement(q - 1)
                        prevstep = 0.5 * beta * np.clip((vec @ second - mu) / scale, -4.0, 4.0)
                        lev = [[], []]
                        for nxt in np.flatnonzero(ng[: row.idx - 9]):
                            if not nxt or ng[nxt - 1] or not np.isfinite(latency[nxt - 1]):
                                continue
                            ix = nxt - 1
                            point = emb[ix] / np.linalg.norm(emb[ix])
                            lev[int(events["resp.corr"].values[nxt] == 0)].append(point)
                        hcount = min(4, len(lev[0]), len(lev[1]))
                        query = emb[q] / np.linalg.norm(emb[q])
                        level = np.mean(np.asarray(lev[1][-hcount:]) @ query) - np.mean(
                            np.asarray(lev[0][-hcount:]) @ query
                        )
                        projection = np.asarray(w["project_displacement"])
                        residual = (
                            level
                            - projection[0]
                            - projection[1:]
                            @ np.array([s, change, prevstep, np.log(latency[q]), num])
                        )
                        center_displacement, sd_displacement, b_displacement = np.asarray(
                            w["coef_displacement"]
                        )[:, 0]
                        slope_mixture = (
                            w["beta_slope"][3]
                            if change > 0 and prevstep > 0
                            else b_displacement * w["flat_flat"][0]
                        )
                        delta_displacement = (
                            0.25
                            * slope_mixture
                            * np.clip((residual - center_displacement) / sd_displacement, -4.0, 4.0)
                        )
                        add_displacement = (
                            np.sqrt(max(0.0, change) * max(0.0, prevstep))
                            * w["weight_support"][0]
                            / (num + w["weight_support"][0])
                        )
                        limit = np.clip(s132 + max(0.0, change), 0.001, 0.999)
                        s = np.clip(
                            min(limit, s + add_displacement) + delta_displacement, 0.001, 0.999
                        )
        xx, yy = w["align_displacement_main"]
        xc = np.clip(s, xx[0], xx[-1])
        s = np.clip(s + 0.99 * (np.interp(xc, xx, yy) - xc), 0.001, 0.999)
        if contiguous and not previous.miss and not row.miss and not row.last_err:
            if "cp_erp" not in locals():
                with np.load(CACHE / "erp" / f"{p}.npz") as z:
                    cp_erp = z["erp"][:, 1, :][:, (z["ms"] >= 200) & (z["ms"] < 500)].astype(float)

            def u_erp(v):
                return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)

            def template_erp(h):
                v = np.median(h, axis=0)
                return u_erp(v - v.mean())

            def waves_erp(end):
                ix = np.arange(end - 9, end)[~ng[end - 9 : end]]
                if not np.all(events["resp.corr"].values[ix] == 1):
                    return None
                v = cp_erp[ix]
                return u_erp(v - v.mean(axis=1, keepdims=True))

            h_erp = []
            for end_erp in range(9, row.idx - 18 + 1, 9):
                v_erp = waves_erp(end_erp)
                if v_erp is not None:
                    h_erp.append(u_erp(v_erp.sum(0)))
            if len(h_erp) >= 4:
                ref_erp = template_erp(h_erp)
                wt_erp = np.clip(template_erp(h_erp[::2]) @ template_erp(h_erp[1::2]), 0.0, 1.0)
                mu_erp, sd_erp, b_erp = np.asarray(w["coef_erp"])[:, 0]

                def sims_erp(end):
                    z = waves_erp(end)
                    return np.array(
                        [ref_erp @ u_erp(np.delete(z, k, axis=0).sum(0)) for k in range(8)]
                        + [ref_erp @ u_erp(z.sum(0))]
                    )

                first_erp = sims_erp(row.idx - 9)
                second_erp = sims_erp(row.idx)
                delta_erp = np.r_[
                    (second_erp[:-1, None] - first_erp[:-1]).flatten(),
                    second_erp[-1] - first_erp[-1],
                ]
                adj_erp = 0.25 * b_erp * np.clip((wt_erp * delta_erp - mu_erp) / sd_erp, -4, 4)
                s = np.clip(s + max(adj_erp.min(), 0.0) + min(adj_erp.max(), 0.0), 0.001, 0.999)
        scores.append(s)
        previous = row
    return np.array(scores)


def replay(d, w):
    baseline = history_score(d, w)
    n = len(baseline)
    p = int(d.person.iloc[0])
    quota = left = int(round(0.2 * n))
    ref = np.array(w["ref_restart"])
    grid = np.zeros((n + 1, quota + 1))
    for h in range(1, n + 1):
        grid[h, 1:] = np.maximum(ref[:, None] + grid[h - 1, :-1], grid[h - 1, 1:]).mean(axis=0)
    b = pd.read_csv(DATA / f"beh_{p}_sart.csv")
    go = b.trigger.values == 44
    valid = b["resp.corr"].values == 1
    blocks = b["blocks.thisN"].values
    with np.load(CACHE / "erp" / f"{p}.npz") as z:
        ms = z["ms"]
        cp = z["erp"][:, 1, :][:, (ms >= 200) & (ms < 500)].astype(float)

    def norm(z):
        return z / max(1e-10, np.linalg.norm(z))

    def get(j):
        i = np.arange(j - 9, j)[go[j - 9 : j]]
        if not valid[i].all():
            return None
        return np.stack([norm(cp[k] - cp[k].mean()) for k in i])

    def unit_mean(waves):
        return norm(waves.mean(axis=0))

    def position(hist, starts, current):
        proto = np.median(hist, axis=0)
        proto = norm(proto - proto.mean())
        return current @ proto - np.median(hist[starts] @ proto)

    mu, sd = w["scale_restart"]
    slope = max(0.0, min(np.quantile(np.asarray(w["beta_restart"])[1:], 0.1, axis=0)))
    xp, yp = np.array(w["map_restart"])

    def adjust(j, r):
        hist = []
        kinds = []
        for q in range(9, j, 9):
            vv = get(q)
            if vv is None:
                continue
            hist.append(unit_mean(vv))
            kinds.append(-1 if q == 9 else int(blocks[q - 9] != blocks[q - 10]))
        if kinds.count(1) < 2 or kinds.count(0) < 2:
            return r, r
        bursts = np.asarray(kinds) == 1
        hist = np.asarray(hist)
        trial = get(j)
        now = unit_mean(trial)
        gap = mu - position(hist, bursts, now)
        raised = min(0.999, r + 0.5 * slope * np.clip(gap / sd, 0, 4))
        anchored = np.interp(raised, xp, yp) + raised - np.clip(raised, xp[0], xp[-1])
        strict = np.clip(0.99 * anchored + 0.01 * raised, 0.001, 0.999)
        if gap <= 1e-10:
            return strict, strict
        checks = [gap]
        for t in range(8):
            checks.append(mu - position(hist, bursts, unit_mean(np.delete(trial, t, axis=0))))
        for k in range(len(hist)):
            checks.append(mu - position(np.delete(hist, k, axis=0), np.delete(bursts, k), now))
        full = np.clip(strict + max(0.0, min(checks) / gap) * (raised - strict), 0.001, 0.999)
        return strict, full

    scores = []
    consumed = False
    last = -100
    for i, row in enumerate(d.itertuples()):
        h = n - i
        r = baseline[i]
        offer = left > 0 and (h == left or r >= grid[h - 1, left] - grid[h - 1, left - 1])
        if n * left <= quota * h:
            consumed = False
        s = r
        if row.idx - last != 9 and row.miss == 0 and not offer and left > 0:
            strict, full = adjust(row.idx, r)
            s = strict
            if not consumed and n * left > quota * h and full > strict + 1.0e-12:
                s = full
                consumed = True
        scores.append(s)
        last = row.idx
        left -= int(offer)
    assert left == 0
    return np.array(scores)
