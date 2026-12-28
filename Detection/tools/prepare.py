"""Link Study A stimuli to reports and construct the participant folds."""

from pathlib import Path
import sys, json, hashlib, argparse
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import backbone as net


def inventory():
    events = []
    folds = {int(p): g for g, people in enumerate(net.split(net.SEED)) for p in people}
    dataset = net.DATA / "dataset_2019"
    for p, f in sorted(folds.items()):
        for s in (1, 2):
            table = pd.read_csv(dataset / f"beh/beh_{p}_s{s}.csv")
            m = loadmat(net.CODE / f"3data/urevent_matfile/{p}_{s}.mat")["mat"]
            idx = np.flatnonzero(np.isin(m[:, 0], [10, 11, 12, 13, 14, 20, 21]))
            np.testing.assert_array_equal(m[idx, 0] >= 20, table.task.eq("vs"))
            y = pd.to_numeric(table.resp_probe_content, errors="coerce")
            d = pd.to_numeric(table.dist_to_probe, errors="coerce")
            keep = d.isin([0, 1]) & y.isin([1, 2, 3, 5]) & (m[idx, 1] == 1)
            for i in np.flatnonzero(keep):
                events.append(
                    [
                        p,
                        s,
                        table.task.iloc[i],
                        int(idx[i]) + 1,
                        int(i),
                        int(m[idx[i], 0]),
                        int(y.iloc[i] in (3, 5)),
                        int(d.iloc[i]),
                        f,
                    ]
                )
    if len(events) != 5145:
        raise ValueError(f"Study A event protocol mismatch: {len(events)} rows")
    return events


def rebuild_inputs(links):
    """Retrain the per-channel classifiers and extract the two-view embeddings."""

    import itertools
    import torch
    from representation import load_window_encoder

    out = ROOT / ".local/rebuilt"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "signals.npz").exists():
        raise FileExistsError(f"Inputs already exist at {out / 'signals.npz'}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the per-electrode models")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    x, y, people, groups = net.load(2019)
    np.testing.assert_array_equal(y, links[:, 8])
    np.testing.assert_array_equal(people, links[:, 0])
    names = loadmat(net.CODE / "code_matlab/pars_stfeats.mat", simplify_cells=True)["chans"].tolist()
    encoder, positions = load_window_encoder(names)
    encoder = encoder.to(net.DEVICE)
    positions = positions.to(net.DEVICE)
    with torch.no_grad():
        embedding = np.concatenate(
            [net.encode_window_views(x[i : i + 32], [encoder], positions)[0] for i in range(0, len(y), 32)]
        )
    del encoder
    artifacts = {"embedding": embedding}
    labels = torch.as_tensor(y, dtype=torch.long, device=net.DEVICE)
    folds = links[:, 9]
    roles = []
    for n in range(1, 5):
        for i, excluded in enumerate(itertools.combinations(range(5), n)):
            key = "".join(str(k) for k in range(5) if k not in excluded)
            roles.append((key, n, i, np.isin(folds, excluded)))

    environment = str(
        (torch.__version__, torch.backends.cudnn.version(), torch.cuda.get_device_name(), net.SEED)
    )
    digest = hashlib.sha256(
        x.tobytes()
        + links.tobytes()
        + environment.encode()
        + Path(net.__file__).read_bytes()
        + Path(__file__).read_bytes()
    ).hexdigest()
    work = out / digest
    work.mkdir(exist_ok=True)
    for channel, features in enumerate(net.wavelet_inputs(x, groups)):
        for key, n, i, held in roles:
            path = work / f"{channel:02d}_{key}.npz"
            if path.exists():
                continue
            torch.use_deterministic_algorithms(n != 1)
            torch.backends.cudnn.deterministic = n != 1
            train, test = net.fit(
                "channel_wavelet", features[~held], labels[~held], [features[~held], features[held]], 200, net.SEED + i
            )
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, held=test, **({"source": train} if n == 2 else {}))
            tmp.replace(path)
        print(f"Channel {channel+1}/32 complete", flush=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    for key, n, i, held in roles:
        source = []
        test = []
        for channel in range(32):
            with np.load(work / f"{channel:02d}_{key}.npz") as fp:
                test.append(fp["held"])
                if n == 2:
                    source.append(fp["source"])
        artifacts["held_" + key] = np.concatenate(test, axis=1)
        if n == 2:
            artifacts["prior_" + key] = net.fit_stacking(source, y[~held], test, net.SEED + i).astype(float)
    with (out / "signals.part").open("wb") as stream:
        np.savez_compressed(stream, **artifacts)
    (out / "signals.part").replace(out / "signals.npz")
    print("Reconstructed inputs:", out / "signals.npz")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--index-only",
        action="store_true",
        help="Build only row keys and stimulus timeline, without filtering EEG.",
    )
    cli.add_argument(
        "--check-scores",
        action="store_true",
        help="Verify predictions with public metadata only, without downloading the EEG.",
    )
    cli.add_argument(
        "--rebuild-inputs",
        action="store_true",
        help="Fetch encoder weights, compute embeddings and retrain 960 per-channel classifiers on CUDA",
    )
    opt = cli.parse_args()
    if opt.rebuild_inputs and (opt.index_only or opt.check_scores):
        cli.error("Use --rebuild-inputs by itself")
    result = net.RESULTS
    result.mkdir(parents=True, exist_ok=True)
    events = inventory()
    if opt.check_scores:
        import csv
        from sklearn.metrics import roc_auc_score

        rows = sorted(events, key=lambda e: (f"sub{e[0]}_{e[1]}", e[4]))
        y = np.array([e[6] for e in rows], dtype=bool)
        scores = pd.read_csv(ROOT / "results/predictions.csv", float_precision="round_trip")
        with (ROOT / "experiment/experiment 1/pooled.csv").open(encoding="utf-8-sig") as fp:
            for entry in csv.DictReader(fp):
                name = entry["model"]
                v = scores[name].to_numpy()
                pred = v > (0.0 if name in ("Jin", "Groot", "Polychroni") else 0.5)
                counts = [sum(pred & y), sum(~pred & ~y), sum(pred & ~y), sum(~pred & y)]
                np.testing.assert_array_equal(counts, [int(entry[k]) for k in ("TP", "TN", "FP", "FN")])
                np.testing.assert_allclose(roc_auc_score(y, v), float(entry["AUROC"]), atol=1e-9, rtol=0)
                print(name, "OK", counts)
        return
    (result / "study_a_event_inventory.json").write_text(
        json.dumps({"keys": [v[:7] for v in events]}), encoding="utf8"
    )
    by_session = {}
    for p, s, task, ref, i, code, y, d, f in events:
        by_session.setdefault(f"sub{p}_{s}", []).append((p, s, int(task == "vs"), ref, i, i + d, d, y, f))
    links = []
    for key, points in sorted(by_session.items()):
        length, status = net.bdf_low_byte_events(net.DATA / f"dataset_2019/eeg/{key}.bdf")
        sample = status[np.isin(status[:, 1], [10, 11, 12, 13, 14, 20, 21]), 0]
        for p, s, t, ref, i, j, d, y, f in points:
            links.append([p, s, t, ref, i, j, d, sample[i], y, f])
    a = np.asarray(links, dtype=np.int32)
    if (
        hashlib.sha256(a.tobytes()).hexdigest()
        != "10110e90e1f97d5456598ff8be55d0a6208b0eb1c93696173ce9b901659ae269"
    ):
        raise ValueError("Study A window order differs from results/predictions.csv")
    fields = "person session vs author_event behavior_trial report_behavior_row steps_before_last_stimulus stimulus_sample_512hz y outer_fold".split()
    path = result / "study_a_probe_links.npz"
    if path.exists():
        with np.load(path) as src:
            np.testing.assert_array_equal(src["trials"], a)
    else:
        np.savez_compressed(path, trials=a, fields=fields)
    net.index_training_timeline()
    if not opt.index_only:
        net.prepare_available(2019)
    print("Matched 5,145 held-out windows.")
    if opt.rebuild_inputs:
        rebuild_inputs(a)


if __name__ == "__main__":
    main()
