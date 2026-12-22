"""Within-person EEG contrasts by task and report."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "experiment 1"))
from benchmark import data, GR, ROOT

CLOCK = (2 * np.arange(360) - 205) / 512  # seconds after physical stimulus onset


def timeline(a):
    """Return block, sample and stimulus in columns 3, 5 and 6, in window order."""
    t = np.load(GR / "study_a_training_timeline.npz")["trials"]
    lookup = {tuple(r): i for i, r in enumerate(t[:, [0, 1, 4]])}
    idx = np.asarray([lookup[tuple(r)] for r in a[:, [0, 1, 4]]])
    assert len(lookup) == len(t) and len(np.unique(idx)) == len(a)
    assert np.array_equal(t[idx][:, [2, 5, 9]], a[:, [2, 7, 9]])
    return t[idx]


import json
import pandas as pd
from scipy import linalg, stats
from scipy.signal import periodogram

SEED, BOOT = 36, 10_000
ENDPOINTS = ["P3", "Alpha", "P1", "N1", "Late", "Theta", "Beta"]
UNITS = ["uV", "ln(uV2)", "uV", "uV", "uV", "ln(uV2)", "ln(uV2)"]
REGIONS = ["Pz", "Fz Pz", "PO3 PO4 O1 O2", "PO3 PO4 O1 O2", "Pz", "F3 Fz F4", "Fz Pz"]
ERP = {"P3": (0.250, 0.600), "P1": (0.050, 0.150), "N1": (0.100, 0.200), "Late": (0.600, 0.900)}
POWER = {"Alpha": (8.5, 12), "Theta": (4, 8), "Beta": (13, 30)}
TEAL, NAVY, RUST, SLATE = "#00766D", "#163349", "#B65F2F", "#4C6675"


def reports(a):
    tl = timeline(a)
    keys, rid, n = np.unique(a[:, [0, 1, 2, 5]], axis=0, return_inverse=True, return_counts=True)
    assert np.all((n == 1) | (n == 2))
    order = np.lexsort((a[:, 7], rid))
    last = order[n.cumsum() - 1]
    first = order[n.cumsum() - n]
    assert np.all(a[first, 8] == a[last, 8]) and np.all(tl[first, 3] == tl[last, 3])

    def combine(v):

        return (v[first] + v[last]) * 0.5

    report = pd.DataFrame(keys, columns=["person", "session", "task", "behavior_row"])
    report["MW"] = a[first, 8]
    report["n_windows"] = n
    report["first_code"] = tl[first, 6]
    report["last_code"] = tl[last, 6]
    report["stimulus"] = [f"{c}:{i}:{j}" for c, i, j in zip(n, tl[first, 6], tl[last, 6])]
    rt = np.zeros(len(a))
    acc = np.zeros(len(a))
    progress = np.zeros(len(report))
    block = np.zeros(len(report), dtype=int)
    required = np.zeros(len(a), dtype=bool)
    for (person, session), idx in report.groupby(["person", "session"]).indices.items():
        raw = pd.read_csv(ROOT / f"data/groningen/dataset_2019/beh/beh_{person}_s{session}.csv")
        win = (a[:, 0] == person) & (a[:, 1] == session)
        rows = raw.iloc[a[win, 4]]
        required[win] = (rows.task.eq("vs") | rows.stimulus.ne("T")).to_numpy()
        assert np.array_equal(rows["count_block_seq"], tl[win, 3])
        rt[win] = pd.to_numeric(rows.rt, errors="coerce").to_numpy(float) / 1000
        acc[win] = pd.to_numeric(rows.acc, errors="coerce").to_numpy(float)
        probes = report.behavior_row.to_numpy()[idx]
        rows = raw.iloc[probes]
        content = pd.to_numeric(rows.resp_probe_content)
        assert np.all(rows.probe_on == 1) and content.isin([1, 2, 3, 5]).all()
        assert np.array_equal(content.isin([3, 5]), a[first[idx], 8])
        assert np.array_equal(rows.count_block_seq, tl[first[idx], 3])
        assert np.array_equal(rows.task.eq("vs"), a[first[idx], 2])
        # The reference schedule includes probes excluded from classification.
        schedule = raw[raw.probe_on == 1]
        g = schedule.groupby("count_block_seq")
        block[idx] = schedule.groupby("task").count_block_seq.rank(method="dense").loc[probes].to_numpy() - 1
        progress[idx] = (g.cumcount() / (g["task"].transform("size") - 1)).loc[probes].to_numpy()
    report["block"] = block
    report["progress"] = progress
    valid = (acc == 1) & np.isfinite(rt) & (rt > 0)
    report["log_rt"] = combine(np.log(np.where(valid, rt, np.nan)))
    # Correct SART inhibitions count toward accuracy but have no latency.
    respond = valid & required
    report["all_correct"] = (acc[first] == 1) & (acc[last] == 1)
    report["opportunities"] = (n * combine(required.astype(float))).astype(int)
    count = (n * combine(respond.astype(float))).astype(int)
    report["timed_responses"] = count
    total = n * combine(np.log(np.where(respond, rt, 1.0)))
    report["response_log_rt"] = total / np.where((count > 0) & report.all_correct, count, np.nan)
    assert len(report) == 2685 and n.sum() == 5145
    return report, combine


def measure(x, clock=CLOCK):
    """Compute prespecified ERP amplitudes and band powers for each channel."""
    cols = {}
    for name, (lo, hi) in ERP.items():
        cols[name] = x[:, :, (clock >= lo) & (clock < hi)].mean(2, dtype=np.float64)
    f, p = periodogram(
        x, fs=256, window=np.hanning(x.shape[-1]), detrend="constant", scaling="density", axis=-1
    )
    for name, (lo, hi) in POWER.items():
        cols[name] = np.log(p[:, :, (f >= lo) & (f <= hi)].sum(2, dtype=np.float64) * (f[1] - f[0]))
    assert np.isfinite(np.stack(list(cols.values()))).all()
    return cols


def adjust_fdr(p):
    """Benjamini–Hochberg adjustment for the false discovery rate."""
    return stats.false_discovery_control(np.asarray(p), method="bh")


def adjust_fwer(p):
    """Holm adjustment for the family-wise error rate."""
    p = np.asarray(p)
    i = np.argsort(p)
    q = np.zeros(len(p))
    q[i] = np.minimum(1, np.maximum.accumulate(p[i] * np.arange(len(p), 0, -1)))
    return q


class Within:
    """OLS after absorbing subject x visit x task fixed effects.

    The first design columns always encode the MW contrasts. Rank selection operates
    on nuisance controls only. CR1 counts absorbed strata in the finite-sample factor.
    """

    def __init__(self, r, extras=(), by_task=False):
        self.people, self.cluster = np.unique(r.person, return_inverse=True)
        self.cells, self.cell, self.count = np.unique(
            r[["person", "session", "task"]].to_numpy(), axis=0, return_inverse=True, return_counts=True
        )
        self.g, self.n = len(self.people), len(r)
        mw = r.MW.to_numpy(dtype=float)[:, None]
        self.n_varied = int(sum(np.ptp(mw[self.cell == j]) > 0 for j in range(len(self.count))))
        nuisance = np.column_stack(
            [pd.get_dummies(r.stimulus, dtype=float), pd.get_dummies(r.block, dtype=float), r.progress]
            + [r[s] for s in extras]
        )
        if by_task:
            task = r.task.to_numpy()[:, None]
            mw = np.hstack((mw * (1 - task), mw * task))
            nuisance = np.hstack((nuisance * (1 - task), nuisance * task))
        self.q = mw.shape[1]
        self.contrasts = np.array([[1, 0], [0, 1], [-1, 1]]) if by_task else np.ones((1, 1))
        self.labels = ["SART", "VS", "VS-SART"] if by_task else ["Pooled"]
        z = self.demean(nuisance)
        _, R, order = linalg.qr(z, mode="economic", pivoting=True)
        keep = order[: np.linalg.matrix_rank(R)]
        self.x = np.column_stack([self.demean(mw), z[:, keep]])
        assert np.linalg.matrix_rank(self.x) == self.x.shape[1]
        self.p = self.x.shape[1] + len(self.cells)
        self.correction = self.g / (self.g - 1) * (self.n - 1) / (self.n - self.p)
        self.inv = np.linalg.pinv(self.x)
        self.crit = stats.t.ppf(0.975, self.g - 1)
        self.ix = [np.flatnonzero(self.cluster == j) for j in range(self.g)]

    def demean(self, y):
        out = np.zeros((len(self.cells), y.shape[1]), dtype=np.float64)
        np.add.at(out, self.cell, y)
        return y - (out / self.count[:, None])[self.cell]

    def fit(self, y):
        dy = self.demean(y)
        beta = self.inv @ dy
        resid = dy - self.x @ beta
        influence = self.contrasts @ self.inv[: self.q]
        u = np.stack([influence[:, idx] @ resid[idx] for idx in self.ix])
        b = self.contrasts @ beta[: self.q]
        se = np.sqrt(self.correction * (u * u).sum(0))
        return dict(
            estimate=b,
            SE=se,
            lower=b - self.crit * se,
            upper=b + self.crit * se,
            p=2 * stats.t.sf(np.abs(b / se), self.g - 1),
        )

    def resample(self, y):

        # Refit nuisance slopes in each bootstrap sample.
        dy = self.demean(y)
        gram = np.stack([self.x[i].T @ self.x[i] for i in self.ix])
        xy = np.stack([self.x[i].T @ dy[i] for i in self.ix])

        def refit(counts):
            xx = np.tensordot(counts, gram, axes=1)
            yx = np.tensordot(counts, xy, axes=1)
            # A resample can omit a rare trigger. Drop redundant nuisance columns only.
            inv = np.linalg.pinv(xx, hermitian=True)
            assert np.allclose((inv @ xx)[:, : self.q, : self.q], np.eye(self.q), atol=1e-7)
            return self.contrasts @ (inv @ yx)[:, : self.q]

        leave = refit(1 - np.eye(self.g))
        rng = np.random.default_rng(SEED)
        counts = rng.multinomial(self.g, np.ones(self.g) / self.g, size=BOOT)
        draws = np.concatenate([refit(c) for c in np.array_split(counts, 100)])
        return np.quantile(draws, [0.025, 0.975], axis=0), leave


def effects(report):
    y = report[ENDPOINTS].to_numpy()
    main = Within(report)
    sd = main.demean(y).std(0, ddof=len(main.cells))
    rows = []
    deleted = []
    for model in (main, Within(report, by_task=True)):
        result = model.fit(y)
        ci, loo = model.resample(y)
        for i, label in enumerate(model.labels):
            for j, ep in enumerate(ENDPOINTS):
                row = {k: v[i, j] for k, v in result.items()}
                rows.append(
                    dict(
                        endpoint=ep,
                        region=REGIONS[j],
                        unit=UNITS[j],
                        contrast=label,
                        boot_low=ci[0, i, j],
                        boot_high=ci[1, i, j],
                        within_SD=sd[j],
                        standardized=row["estimate"] / sd[j],
                        **row,
                    )
                )
                for person, value in zip(model.people, loo[:, i, j]):
                    deleted.append(dict(excluded=person, contrast=label, endpoint=ep, estimate=value))
    rows = pd.DataFrame(rows)
    pooled = rows.contrast.eq("Pooled")
    confirm = rows.endpoint.isin(ENDPOINTS[:2])
    for mask, family, adjust in [
        (pooled & confirm, "Primary Holm (2)", adjust_fwer),
        (pooled & ~confirm, "Secondary BH (5)", adjust_fdr),
        (rows.contrast.eq("VS-SART"), "Interactions BH (7)", adjust_fdr),
        (rows.contrast.isin(["SART", "VS"]), "By task BH (14)", adjust_fdr),
    ]:
        rows.loc[mask, "family"] = family
        rows.loc[mask, "adjusted_p"] = adjust(rows.loc[mask, "p"])
    rows.to_csv(OUT / "effects.csv", index=False, lineterminator="\n")
    pd.DataFrame(deleted).to_csv(OUT / "leave_one_person_out.csv", index=False, lineterminator="\n")
    return main, rows


def sensitivity(r):
    rows = []
    for label, s, extra in [
        ("All reports", r, []),
        ("Frontal peak-to-peak", r, ["frontal_log_ptp"]),
        ("Correct response subset", r.dropna(subset=["log_rt"]), []),
        ("Correct response + log RT", r.dropna(subset=["log_rt"]), ["log_rt"]),
        ("Two windows", r[r.n_windows == 2], []),
        ("One window", r[r.n_windows == 1], []),
    ]:
        m = Within(s, extra)
        out = m.fit(s[ENDPOINTS[:2]].to_numpy())
        for j, ep in enumerate(ENDPOINTS[:2]):
            rows.append(
                dict(
                    analysis=label,
                    endpoint=ep,
                    N=m.n,
                    G=m.g,
                    cells=len(m.cells),
                    varying_cells=m.n_varied,
                    **{k: v[0, j] for k, v in out.items()},
                )
            )
    frame = pd.DataFrame(rows)
    frame["adjusted_p"] = np.nan
    frame.loc[2:, "adjusted_p"] = adjust_fdr(frame.loc[2:, "p"])
    frame.to_csv(OUT / "sensitivity.csv", index=False, lineterminator="\n")
    return frame


def response_sensitivity(r):
    """Estimate task-specific effects with and without response-time adjustment."""
    correct = r[r.all_correct].copy()
    timed = correct.dropna(subset=["response_log_rt"]).copy()
    timed["sart_rt"] = timed.response_log_rt * (timed.task == 0)
    timed["vs_rt"] = timed.response_log_rt * (timed.task == 1)
    support = []
    for code, name in enumerate(["SART", "VS"]):
        t = r[r.task == code]
        keep = t[t.all_correct]
        support.append(
            dict(
                task=name,
                reports=len(t),
                original_all_RT=t.log_rt.notna().sum(),
                all_correct=len(keep),
                no_opportunity=(keep.opportunities == 0).sum(),
                timed=keep.response_log_rt.notna().sum(),
                missing_required=(keep.timed_responses != keep.opportunities).sum(),
            )
        )
    pd.DataFrame(support).to_csv(OUT / "response_coverage.csv", index=False, lineterminator="\n")
    rows = []
    for label, s, adjust in [
        ("All correct", correct, False),
        ("Correct with opportunity", timed, False),
        ("Correct with opportunity + RT", timed, True),
    ]:
        for split in (False, True):
            extra = (["response_log_rt"] if split else ["sart_rt", "vs_rt"]) if adjust else []
            m = Within(s, extra, by_task=split)
            o = m.fit(s[ENDPOINTS[:2]].to_numpy())
            for i, scope in enumerate(m.labels):
                if scope == "VS-SART":
                    continue
                mask = np.ones(len(s), dtype=bool) if not split else s.task.to_numpy() == i
                t = s[mask]
                groups = t.groupby(["person", "session", "task"]).MW.nunique()
                for j, ep in enumerate(ENDPOINTS[:2]):
                    rows.append(
                        dict(
                            analysis=label,
                            endpoint=ep,
                            scope=scope,
                            reports=len(t),
                            people=t.person.nunique(),
                            cells=len(groups),
                            varying=(groups > 1).sum(),
                            **{k: v[i, j] for k, v in o.items()},
                        )
                    )
    frame = pd.DataFrame(rows)
    frame["exploratory_BH_18"] = adjust_fdr(frame.p)
    frame.to_csv(OUT / "response_sensitivity.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(support).to_string(index=False), flush=True)
    print(frame.to_string(index=False), flush=True)


def maps(x, names, join, values, main, rows):
    """Pointwise CR1; three distinct exploratory BH families."""

    def frame(y, columns):
        return pd.DataFrame(dict(**columns, **{k: v[0] for k, v in main.fit(y).items()}))

    pz = names.index("Pz")
    erp = frame(join(x[:, pz].astype(float)), dict(ms=CLOCK * 1000))
    erp["adjusted_p"] = adjust_fdr(erp.p)
    mask = (CLOCK >= 0.25) & (CLOCK < 0.6)
    assert np.isclose(erp.estimate[mask].mean(), rows.estimate.iloc[0])
    erp.to_csv(OUT / "erp_Pz.csv", index=False, lineterminator="\n")
    scalp = pd.concat(
        [frame(join(values[k]), dict(channel=names, endpoint=k)) for k in ENDPOINTS], ignore_index=True
    )
    scalp["adjusted_p"] = adjust_fdr(scalp.p)
    scalp.to_csv(OUT / "scalp.csv", index=False, lineterminator="\n")
    # Correct across all 32 × 14 × 30 cells, including electrodes omitted from the plot.
    centers = (CLOCK[:233:8] + CLOCK[127::8]) / 2
    tf = []
    for k, name in enumerate(names):
        z = np.lib.stride_tricks.sliding_window_view(x[:, k], 128, axis=1)[:, ::8]
        f, p = periodogram(z, fs=256, window=np.hanning(128), axis=-1, detrend="constant", scaling="density")
        band = (f >= 4) & (f <= 30)
        ti, fi = np.meshgrid(centers * 1000, f[band], indexing="ij")
        y = join(np.log(p[:, :, band].astype(np.float64)).reshape(len(x), -1))
        tf.append(frame(y, dict(channel=name, ms=ti.ravel(), Hz=fi.ravel())))
    tf = pd.concat(tf, ignore_index=True)
    tf["adjusted_p"] = adjust_fdr(tf.p)
    tf.to_csv(OUT / "time_frequency.csv", index=False, lineterminator="\n")
    return erp, scalp, tf


def map_series(report, join, values, names, rows):
    """Estimate task contrasts at all electrodes."""
    out = []
    for mod in (Within(report), Within(report, by_task=True)):
        for k in ("P3", "Alpha"):
            result = mod.fit(join(values[k]))
            for i, contrast in enumerate(mod.labels):
                vals = result["estimate"][i]
                ids = [names.index(s) for s in (["Pz"] if k == "P3" else ["Fz", "Pz"])]
                fixed = rows[(rows.contrast == contrast) & (rows.endpoint == k)].estimate.iloc[0]
                np.testing.assert_allclose(vals[ids].mean(), fixed, atol=2e-7)
                out.append(
                    pd.DataFrame(
                        dict(
                            contrast=contrast,
                            endpoint=k,
                            channel=names,
                            **{key: v[i] for key, v in result.items()},
                        )
                    )
                )
    tab = pd.concat(out, ignore_index=True)
    for key in ["P3", "Alpha"]:
        k = tab[tab.endpoint == key].pivot(index="channel", columns="contrast", values="estimate")
        np.testing.assert_allclose(k.VS - k.SART, k["VS-SART"], atol=1e-9)
    # The 192 exploratory electrode contrasts form a separate family.
    more = tab.contrast != "Pooled"
    tab.loc[more, "bh_additional_192"] = adjust_fdr(tab.loc[more, "p"])
    tab.to_csv(OUT / "scalp_by_task.csv", index=False, lineterminator="\n")
    return tab


def plot(erp, scalp, tf, rows, names):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator
    from mne.channels import make_standard_montage

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": NAVY,
            "axes.edgecolor": "#BED0D3",
            "axes.labelcolor": SLATE,
            "axes.titlecolor": NAVY,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "pdf.fonttype": 42,
            "axes.labelsize": 10,
        }
    )
    cmap = LinearSegmentedColormap.from_list("association", [TEAL, "#FAFAF6", RUST])

    def savefig(fig, name):
        for ext in (".pdf", ".png"):
            fig.savefig(OUT / (name + ext), dpi=280, bbox_inches="tight", pad_inches=0.12, facecolor="white")
        plt.close(fig)

    def colorbar(fig, ax, artist, label):
        cb = fig.colorbar(artist, ax=ax, shrink=0.77, pad=0.04, aspect=19)
        cb.outline.set_visible(False)
        cb.ax.set_ylabel(label, fontsize=9)
        cb.locator = MaxNLocator(4)
        cb.update_ticks()

    from matplotlib.patches import Arc
    from matplotlib import colors
    from scipy.interpolate import LinearNDInterpolator
    from matplotlib.lines import Line2D

    # Interpolation affects display only.
    fig = plt.figure(figsize=(13.7, 6.92), facecolor="white")
    cm = LinearSegmentedColormap.from_list(
        "signed",
        ["#1C4D7D", "#377EA9", "#8BC4D3", "#D7EAF0", "#FAF9F4", "#F7DFCA", "#EDA86C", "#D36D40", "#973D31"],
        N=257,
    )

    def title(x, y, letter, head):
        fig.text(x, y, letter, fontsize=16, color=TEAL, weight="bold")
        fig.text(x + 0.024, y, head, fontsize=13.5, color=NAVY, weight="bold")

    title(0.012, 0.952, "A", "Pz voltage difference")
    title(0.409, 0.952, "B", "Late positive voltage   ·   250–600 ms")
    title(0.012, 0.495, "C", "Pz time–frequency difference")
    title(0.409, 0.495, "D", "Alpha power   ·   8.5–12 Hz")
    for ypos in [0.556, 0.072]:
        fig.add_artist(
            Line2D([0.012, 0.99], [ypos, ypos], transform=fig.transFigure, lw=0.75, color="#D2E1E5")
        )
    ax = fig.add_axes([0.067, 0.664, 0.305, 0.235])
    ax.axvspan(250, 600, color="#EDF2F6", lw=0)
    ax.axhline(0, c="#8CA0AE", lw=0.8)
    ax.axvline(0, c=SLATE, lw=1, ls=":")
    ax.fill_between(erp.ms, erp.lower, erp.upper, color="#77BDB8", alpha=0.39, lw=0)
    ax.plot(erp.ms, erp.estimate, color="#00776D", lw=1.75)
    ax.text(
        425,
        0.93,
        "P3",
        ha="center",
        va="top",
        fontsize=10,
        weight="bold",
        color=SLATE,
        transform=ax.get_xaxis_transform(),
    )
    ax.set(
        xlim=[-400, 1000],
        ylabel="Voltage (µV)",
        xlabel="Time from stimulus (ms)",
        xticks=[-400, -200, 0, 200, 400, 600, 800, 1000],
    )
    ax.tick_params(labelsize=9.4)
    ax = fig.add_axes([0.067, 0.203, 0.269, 0.228])
    val = tf[tf.channel == "Pz"].pivot(index="Hz", columns="ms", values="estimate")
    lim = np.ceil(np.abs(val.to_numpy()).max() * 20) / 20
    art = ax.pcolormesh(
        val.columns, val.index, val, cmap=cm, shading="nearest", vmin=-lim, vmax=lim, rasterized=True
    )
    ax.axvline(0, color=NAVY, lw=1, ls=":")
    ax.set(ylabel="Frequency (Hz)", xlabel="Window center from stimulus (ms)", yticks=[4, 8, 12, 18, 24, 30])
    ax.tick_params(labelsize=9.4)
    cb = fig.colorbar(art, cax=fig.add_axes([0.345, 0.203, 0.008, 0.228]), ticks=[-lim, 0, lim])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.8, length=2.2)
    cb.ax.set_title("log PSD", fontsize=9, fontweight="normal", color=SLATE, pad=8)
    pos = make_standard_montage("standard_1020").get_positions()["ch_pos"]
    xyz = np.array([pos[name] for name in names])
    center = np.linalg.lstsq(np.c_[2 * xyz, np.ones(len(xyz))], (xyz**2).sum(1), rcond=None)[0][:3]
    pts = xyz - center
    radius = np.linalg.norm(pts[:, :2], axis=1)
    theta = np.arctan2(radius, pts[:, 2])
    xy = pts[:, :2] * (theta / np.maximum(radius, 1e-10))[:, None] / theta.max() * 0.93
    mesh = np.linspace(-1, 1, 300)
    xx, yy = np.meshgrid(mesh, mesh)
    # Extend the interpolant radially beyond the convex hull.
    from scipy.spatial import ConvexHull

    hull = ConvexHull(xy).equations
    ext = np.max(
        (hull[:, 0, None, None] * xx + hull[:, 1, None, None] * yy) / (-hull[:, 2, None, None]), axis=0
    )
    factor = np.maximum(1, ext * 1.000001)
    for i, k in enumerate(["P3", "Alpha"]):
        frame = (
            scalp[scalp.endpoint == k]
            .pivot(index="channel", columns="contrast", values="estimate")
            .loc[names]
        )
        step = 0.25 if i == 0 else 0.025
        lim = step * np.ceil(np.abs(frame.to_numpy()).max() / step)
        norm = colors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        ybase = 0.648 - 0.456 * i
        for j, (col, name) in enumerate(
            [("Pooled", "Pooled"), ("SART", "SART"), ("VS", "Visual search"), ("VS-SART", "VS − SART")]
        ):
            mid = 0.472 + 0.1325 * j
            ax = fig.add_axes([mid - 0.063, ybase, 0.126, 0.234])
            vals = frame[col].to_numpy()
            piece = LinearNDInterpolator(xy, vals)(xx / factor, yy / factor)
            piece[xx * xx + yy * yy > 1] = np.nan
            ax.imshow(
                piece, origin="lower", extent=(-1, 1, -1, 1), cmap=cm, norm=norm, interpolation="bilinear"
            )
            ax.add_patch(Circle((0, 0), 1, fill=False, ec=SLATE, lw=1.05))
            ax.plot([-0.13, 0, 0.13], [0.994, 1.128, 0.994], color=SLATE, lw=1.05)
            for side in [-1, 1]:
                ax.add_patch(
                    Arc(
                        (side * 0.974, 0.02),
                        0.195,
                        0.45,
                        theta1=-84 if side > 0 else 96,
                        theta2=84 if side > 0 else 264,
                        color=SLATE,
                        lw=1,
                    )
                )
            ax.scatter(*xy.T, s=7, facecolors=NAVY, edgecolors="white", linewidth=0.22, zorder=3)
            for lab in ["Pz"] if k == "P3" else ["Pz", "Fz"]:
                x0, y0 = xy[names.index(lab)]
                ax.scatter(x0, y0, s=41, edgecolor=NAVY, linewidth=1.15, facecolor="white", zorder=5)
            ax.set(xlim=(-1.13, 1.13), ylim=(-1.05, 1.15), aspect="equal")
            ax.axis("off")
            fig.text(mid, ybase + 0.247, name, ha="center", fontsize=10.5, weight="bold", color=NAVY)
            avg = rows[(rows.contrast == col) & (rows.endpoint == k)].estimate.iloc[0]
            text = (f"Pz   {avg:+.2f} µV" if i == 0 else f"Fz/Pz   {avg:+.3f}").replace("-", "−")
            fig.text(mid, ybase - 0.023, text, fontsize=9.8, ha="center", color=SLATE)
        bar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cm),
            cax=fig.add_axes([0.943, ybase + 0.020, 0.010, 0.188]),
            ticks=[-lim, 0, lim],
        )
        bar.ax.tick_params(length=2.2, labelsize=9)
        bar.ax.set_title(
            "µV" if i == 0 else "log power", fontsize=9.2, color=SLATE, fontweight="normal", pad=8
        )
        bar.outline.set_visible(False)
    fig.text(
        0.012,
        0.025,
        "Mind wandering minus task-related reports. White rings mark prespecified electrodes. The last map in each row shows the task interaction.",
        color=SLATE,
        fontsize=10.1,
    )
    savefig(fig, "physiology")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(top=0.85, bottom=0.19, left=0.18, right=0.965, wspace=0.12)
    for ax, title in zip(axes, ["A   Within-context contrasts", "B   Task interaction"]):
        ax.set_title(title, loc="left", pad=11)
        ax.axvline(0, c=SLATE, lw=0.85)
        for line in range(len(ENDPOINTS)):
            if line % 2 == 0:
                ax.axhspan(line - 0.49, line + 0.49, color="#F2F6F6", zorder=-2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Difference in within-context SD units", labelpad=7)
    for category, d, color, mark in [
        ("Pooled", -0.23, NAVY, "D"),
        ("SART", 0, TEAL, "o"),
        ("VS", 0.23, RUST, "o"),
        ("VS-SART", 0, NAVY, "D"),
    ]:
        ax = axes[int(category == "VS-SART")]
        v = rows[rows.contrast == category].set_index("endpoint").loc[ENDPOINTS]
        ax.errorbar(
            v.standardized,
            np.arange(len(v)) + d,
            xerr=(v.upper - v.estimate) / v.within_SD,
            color=color,
            fmt=mark,
            ms=4,
            capsize=2,
            lw=1.1,
            label=category.replace("VS-SART", "VS minus SART"),
        )
    axes[0].set_yticks(
        range(len(ENDPOINTS)),
        [
            "Pz · P3",
            "Fz/Pz · Alpha",
            "Posterior · P1",
            "Posterior · N1",
            "Pz · Late",
            "Frontal · Theta",
            "Fz/Pz · Beta",
        ],
    )
    axes[0].set_ylim(len(ENDPOINTS) - 0.5, -0.5)
    for ax in axes:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)
    fig.text(
        0.18,
        0.045,
        "Points show adjusted differences. Bars show 95% intervals clustered by participant. "
        "Only pooled P3 and alpha are primary.",
        fontsize=9,
        color=SLATE,
    )
    savefig(fig, "task_effects")


def run():
    x, a, names = data()
    report, join = reports(a)
    for path in sorted((GR / "epochs_2019").glob("*.npz")):
        with np.load(path) as f:
            assert f["rereference"].item() == "EXG5+EXG6"
    residual = np.max(np.abs(x[:, :, 51:103].mean(2, dtype=np.float64)))
    assert residual < 1e-4
    frontal = np.ptp(x[:, [names.index(s) for s in ["Fp1", "Fp2"]]], axis=-1)
    report["frontal_log_ptp"] = join(np.log(frontal.astype(float)).mean(1))
    values = measure(x)
    for ep, region in zip(ENDPOINTS, REGIONS):
        channels = [names.index(c) for c in region.split()]
        report[ep] = join(values[ep][:, channels].mean(1))
    report.to_csv(OUT / "report_features.csv", index=False, lineterminator="\n")
    response_sensitivity(report)
    print("Reports:", len(report), "people:", report.person.nunique(), flush=True)
    main, rows = effects(report)
    print(rows.iloc[:7].to_string(index=False), flush=True)
    check = sensitivity(report)
    print(check.to_string(index=False), flush=True)
    erp, scalp, tf = maps(x, names, join, values, main, rows)

    def family(frame):
        return dict(
            n=len(frame),
            min_adjusted_p=frame.adjusted_p.min(),
            discoveries=int((frame.adjusted_p < 0.05).sum()),
        )

    info = dict(
        unit="probe report",
        contrast="mind wandering minus task-related thought",
        fixed_effects="participant × session × task",
        covariates=["window count and stimulus sequence", "task block", "probe position within block"],
        windows=len(x),
        reports=len(report),
        MW_reports=int(report.MW.sum()),
        singleton_reports=int((report.n_windows == 1).sum()),
        people=main.g,
        strata=len(main.cells),
        varied_strata=main.n_varied,
        rank=main.p,
        task={"0": "SART", "1": "visual search"},
        preprocessing="model.backbone.prepare_session",
        sample_rate_hz=256,
        raw_rate_hz=512,
        reference="EXG5/EXG6 mean",
        passband_hz=[0.5, 40],
        baseline_slice=[51, 103],
        baseline_max_abs_uV=residual,
        clock_seconds="(2*n-205)/512; n=0,...,359",
        minimum_clock=CLOCK[0],
        maximum_clock=CLOCK[-1],
        stimulus_boundary="sample 102 at -1.953125 ms, sample 103 at +1.953125 ms",
        uV_abs_quantiles=np.quantile(np.abs(x), [0.5, 0.95, 0.99, 0.999, 1]).tolist(),
        quantiles=[0.5, 0.95, 0.99, 0.999, 1],
        frontal_ptp_uV=np.quantile(frontal, [0.5, 0.95, 0.99, 0.999, 1]).tolist(),
        endpoints=dict(zip(ENDPOINTS, REGIONS)),
        erp_seconds_left_closed=ERP,
        frequency_Hz_closed=POWER,
        power="Natural log of integrated Hann periodogram power, averaged over channels and windows",
        tf=dict(window="Hann", samples=128, hop=8, frequencies_hz=list(range(4, 31, 2))),
        inference="Participant-clustered CR1, two-sided t tests and percentile bootstrap intervals",
        seed=SEED,
        bootstrap_draws=BOOT,
        bootstrap_unit="participant",
        frontal_proxy="Mean log peak-to-peak voltage at Fp1 and Fp2",
        response_supplement="Correct trials with task-specific log RT slopes. No-go trials contribute to accuracy only.",
        exploratory={"erp": family(erp), "scalp": family(scalp), "tf": family(tf)},
    )
    (OUT / "physiology.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf8")
    print("Exploratory families", info["exploratory"], flush=True)
    plot(erp, map_series(report, join, values, names, rows), tf, rows, names)


if __name__ == "__main__":
    if "--maps" in sys.argv:
        x, a, names = data()
        report, join = reports(a)
        rows = pd.read_csv(OUT / "effects.csv")
        maps_now = map_series(report, join, measure(x), names, rows)
        plot(pd.read_csv(OUT / "erp_Pz.csv"), maps_now, pd.read_csv(OUT / "time_frequency.csv"), rows, names)
    else:
        run()
