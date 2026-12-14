"""Kam et al. (2025), OSF 9hrny. Port of cnn_1_extractfeatures.m and cnn_2_kfold.m."""

from pathlib import Path
import os, warnings, zipfile, time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / "upstream/Kam2025_OSF_9hrny.zip"
freq = np.arange(4.0, 31.0)
options = dict(
    peak_width_limits=(0.5, 12.0),
    max_n_peaks=3,
    min_peak_height=0.3,
    peak_threshold=2.0,
    aperiodic_mode="fixed",
    verbose=False,
)


def fit_chunk(ps):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fooof import FOOOF

        fm = FOOOF(**options)
        vals = np.zeros_like(ps)
        bad = []
        for j, x in enumerate(ps):
            fm.fit(freq, x)
            if not fm.has_model or not np.isfinite(fm._ap_fit).all():
                # Use a log-linear background when the fit fails numerically.
                m = np.polyval(np.polyfit(np.log10(freq), np.log10(x), 1), np.log10(freq))
                bad.append(j)
            else:
                m = fm._ap_fit
            vals[j] = x - 10.0**m
        return vals, bad


def spectrum():
    from benchmark import data
    import multiprocessing as mp

    with zipfile.ZipFile(SRC) as z:
        assert b"4:1:30" in z.read("cnn_1_extractfeatures.m")
    X, a, _ = data()
    # Match FieldTrip’s Hann taper, power-of-two padding and 4–30 Hz grid.
    h = np.hanning(360)
    freq_idx = (2 * freq).astype(int)
    ps = np.empty((len(a), 32, 27))
    for i in range(0, len(a), 128):
        x = X[i : i + 128].astype("float64")
        fft = np.fft.rfft((x - x.mean(2, keepdims=True)) * h, n=512, axis=2)
        ps[i : i + 128] = np.abs(fft[:, :, freq_idx]) ** 2 * (2 / (256 * h.dot(h)))
    del X, x, fft
    assert ps.min() > 0
    ps = ps.reshape(-1, 27)
    cache = OUT / "spectral_cnn_features.npz"
    n = 0
    v = np.empty_like(ps)
    bad = []
    if cache.exists():
        with np.load(cache) as arch:
            n = len(arch["v"])
            v[:n] = arch["v"]
            bad = list(arch["bad"])
    if n == len(ps):
        return v.reshape(-1, 32, 27), bad
    t = time.time()
    with mp.get_context("spawn").Pool(6) as pool:
        for i, (z, b) in enumerate(pool.imap(fit_chunk, (ps[j : j + 200] for j in range(n, len(ps), 200)))):
            bad.extend([n + q for q in b])
            v[n : n + len(z)] = z
            n += len(z)
            if (i + 1) % 60 == 0 or n == len(ps):
                with cache.with_suffix(".tmp").open("wb") as f:
                    np.savez(f, v=v[:n].astype("float32"), bad=np.asarray(bad, dtype=int))
                cache.with_suffix(".tmp").replace(cache)
                print(
                    "FOOOF", n, len(ps), "fallbacks", len(bad), "seconds", round(time.time() - t), flush=True
                )
    return v.astype("float32").reshape(-1, 32, 27), bad


def train(x, bad):
    from benchmark import A, save
    import torch
    from torch import nn
    from csv import writer

    device = torch.device("cuda")
    batch_size = 120
    torch.set_num_threads(1)
    with zipfile.ZipFile(SRC) as src:
        net = src.read("cnn_2_kfold.m").decode("utf8", "replace")
        assert all(
            k in net
            for k in ["filterSize = 7", "numFilters = 25", "convolution1dLayer(5,20", "dropoutLayer(0.1)"]
        )
    score = np.full(len(A), np.nan)
    folds = []
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with (OUT / "spectral_cnn_training.csv").open("w", newline="") as file:
        csv = writer(file)
        csv.writerow(["fold", "epoch", "train_cross_entropy", "train_acc", "batches", "seconds"])
        for f in range(5):
            torch.manual_seed(36 + f)
            tr = np.flatnonzero(A[:, 9] != f)
            va = np.flatnonzero(A[:, 9] == f)
            y = A[tr, 8]
            cases = [np.flatnonzero(y == c) for c in (0, 1)]
            rng = np.random.RandomState(36)
            ix = np.concatenate(
                [np.arange(len(tr))]
                + [rng.choice(g, max(map(len, cases)) - len(g), replace=True) for g in cases]
            )
            trainset = x[tr[ix]].astype(np.float32)
            m = trainset.mean(axis=(0, 2), keepdims=True)
            sd = trainset.std(axis=(0, 2), keepdims=True, ddof=1)
            assert sd.min() > 0 and np.isfinite(sd).all()
            tx = torch.as_tensor((trainset - m) / sd, device=device)
            ty = torch.as_tensor(A[tr[ix], 8].astype("int64"), device=device)
            vx = torch.as_tensor(((x[va] - m) / sd).astype(np.float32), device=device)
            model = nn.Sequential(
                nn.Conv1d(32, 25, 7, padding=3),
                nn.ReLU(),
                nn.Conv1d(25, 20, 5, padding=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Dropout(0.1),
                nn.Linear(20, 2),
            )
            for k in (0, 2, 7):
                nn.init.zeros_(model[k].bias)
                if k == 2:
                    nn.init.kaiming_normal_(model[k].weight)
                else:
                    nn.init.xavier_uniform_(model[k].weight)
            model = model.to(device)
            opt = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7, fused=True)
            t0 = time.time()

            for ep in range(1, 201):
                model.train()
                acc = torch.zeros(2, device=device)
                batches = torch.randperm(len(tx), device=device).split(batch_size)
                for sel in batches:
                    opt.zero_grad(set_to_none=True)
                    pred = model(tx[sel])
                    loss = nn.functional.cross_entropy(pred, ty[sel])
                    loss.backward()
                    opt.step()
                    acc[0] += loss.detach() * len(sel)
                    acc[1] += (pred.detach().argmax(1) == ty[sel]).sum()
                ce, ac = (acc / len(tx)).tolist()
                assert np.isfinite(ce)
                csv.writerow([f, ep, ce, ac, len(batches), time.time() - t0])
                if ep % 50 == 0:
                    print(f, "epoch", ep, "loss", round(ce, 4), "acc", round(ac, 4), flush=True)
                    file.flush()
            model.eval()
            with torch.no_grad():
                score[va] = torch.cat([model(part).softmax(1)[:, 1] for part in vx.split(batch_size)]).cpu().numpy()
            folds.append(
                dict(
                    fold=f,
                    train=len(tr),
                    after_sample=len(ix),
                    test=len(va),
                    seed=36 + f,
                    train_ce=ce,
                    train_acc=ac,
                )
            )
    save(
        "Kam",
        score,
        "prob",
        dict(
            source="https://osf.io/9hrny/",
            files="upstream/Kam2025_OSF_9hrny.zip",
            implementation="Two-layer temporal CNN on aperiodic-adjusted power spectra",
            fooof_cfg=options,
            failed_log_linear_replacements=len(bad),
            frequencies_hz=freq,
            optimizer=type(opt).__name__,
            learning_rate=opt.param_groups[0]["lr"],
            epsilon=opt.param_groups[0]["eps"],
            epochs=ep,
            batch_size=batch_size,
            sampling="Random oversampling within the training fold (seed 36)",
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
            folds=folds,
        ),
    )


if __name__ == "__main__":
    x, bad = spectrum()
    train(x, bad)
