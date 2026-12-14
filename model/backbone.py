"""Study A preprocessing, per-channel classifiers and calibration."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/groningen"
CODE = ROOT / "upstream/MW_EEG_CNN"
RESULTS = ROOT / "results/groningen"
DEVICE = torch.device("cuda")
SEED = 36


def channel_names(year):
    matlab = CODE / "code_matlab"
    names = loadmat(matlab / "pars_stfeats.mat", simplify_cells=True)["chans"].tolist()
    if year == 2019:
        lookup = {
            standard.lower(): source
            for source, standard in loadmat(matlab / "bs2is.mat", simplify_cells=True)["bs2is"]
        }
    else:
        lookup = {label.lower(): f"A{idx}" for idx, label in enumerate(names, 1)}
    return [lookup[name.lower()] for name in names]


def event_inventory(year):
    if year != 2019:
        raise ValueError("This project is for Study A (2019).")
    result = defaultdict(list)
    for person, session, _, _, row, trigger, state in json.loads(
        (RESULTS / "study_a_event_inventory.json").read_bytes()
    )["keys"]:
        result[f"sub{person}_{session}"].append((row, trigger, state))
    return result


def selected_events(year, key, events, target):
    if year == 2019:
        ordered = events[np.isin(events[:, 2], [10, 11, 12, 13, 14, 20, 21])]
        ref = loadmat(CODE / f"3data/urevent_matfile/{key[3:]}.mat")["mat"][:, 0]
        ref = ref[np.isin(ref, [10, 11, 12, 13, 14, 20, 21])]
        np.testing.assert_array_equal(ordered[:, 2], ref)
        rows, code, state = np.asarray(target).T
        np.testing.assert_array_equal(ordered[rows, 2], code)
        return ordered[rows, 0], state
    positions, labels = [], []
    for codes, rows, states in target:
        relevant = events[np.isin(events[:, 2], np.unique(codes))]
        recorded = relevant[:, 2]
        start = len(codes) - len(recorded)
        if start >= 0 and np.array_equal(codes[start:], recorded):
            keep = rows >= start
            positions.extend(relevant[rows[keep] - start, 0])
            labels.extend(states[keep])
        else:
            raise ValueError(f"{key}: event sequence needs subject-specific reconciliation")
    return np.asarray(positions), np.asarray(labels, dtype=int)


def prepare_session(year, source, target, names):
    # Mastoid channels 133 and 134 in preprocessing.m.
    mastoids = ["EXG5", "EXG6"]
    ids = names + mastoids + ["Status"]
    raw = mne.io.read_raw_bdf(source, include=ids, preload=False, verbose="ERROR")
    assert raw.info["sfreq"] == 512
    events = mne.find_events(raw, mask=255, uint_cast=True, shortest_event=1, verbose="ERROR")
    positions, states = selected_events(year, source.stem, events, target)
    picks = names + mastoids
    voltages = raw.get_data(picks=picks)
    signal = voltages[:-2] - voltages[-2:].mean(axis=0)
    del voltages
    low, high = (0.5, 40) if year == 2019 else (0.1, 42)
    mne.filter.filter_data(signal, 512, low, high, copy=False, verbose="ERROR")
    start = round(-0.4 * 512)
    epoch_fixed = np.arange(start, start + 720)
    index = positions[:, None] + epoch_fixed
    if not np.all((index >= 0) & (index < signal.shape[1])):
        raise ValueError(f"{source.name}: a requested epoch crosses the recording boundary")
    epochs = signal[:, index].transpose(1, 0, 2)
    del signal
    down = resample_poly(epochs, 1, 2, axis=-1)
    del epochs
    # EEGLAB includes time zero in the baseline and stores amplitudes in µV.
    down = (down - down[:, :, 51:103].mean(axis=2, keepdims=True)) * 1e6
    return down.astype(np.float32), states.astype(np.uint8), positions


def prepare_available(year):
    inventory = event_inventory(year)
    names = channel_names(year)
    records = DATA / f"dataset_{year}/eeg"
    folder = RESULTS / f"epochs_{year}"
    folder.mkdir(exist_ok=True)
    for source in sorted(records.glob("*.bdf")):
        dest = folder / (source.stem + ".npz")
        if source.stem not in inventory:
            continue
        if dest.exists():
            with np.load(dest) as cached:
                if "rereference" in cached and cached["rereference"].item() == "EXG5+EXG6":
                    continue
        start = time.monotonic()
        x, y, positions = prepare_session(year, source, inventory[source.stem], names)
        arrays = dict(eeg=x, y=y, sample=positions, rereference="EXG5+EXG6")
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as output:
            np.savez(output, **arrays)
        temp.replace(dest)
        print(
            year,
            source.stem,
            len(y),
            np.bincount(y, minlength=2).tolist(),
            round(time.monotonic() - start, 1),
            "seconds",
            flush=True,
        )
    return len(list(folder.glob("*.npz")))


def bdf_low_byte_events(path):
    """Read only the BioSemi status channel."""
    with path.open("rb") as f:
        fixed = f.read(256)
        size, records = int(fixed[184:192]), int(fixed[236:244])
        channels = int(fixed[252:256])
        extra = f.read(size - 256)
    if fixed[:8] != b"\xffBIOSEMI" or size != (channels + 1) * 256 or records <= 0:
        raise ValueError(f"Unexpected BDF header geometry for {path.name}")
    labels = [extra[16 * k : 16 * (k + 1)].strip() for k in range(channels)]
    base = 216 * channels
    samples = [int(extra[base + 8 * k : base + 8 * (k + 1)]) for k in range(channels)]
    channel = labels.index(b"Status")
    if samples[channel] / float(fixed[244:252]) != 512:
        raise ValueError(f"Unexpected Status sample rate for {path.name}")
    stride = 3 * sum(samples)
    if size + stride * records != path.stat().st_size:
        raise ValueError(f"BDF data length does not match its header for {path.name}")
    raw_bytes = np.memmap(path, dtype=np.uint8, mode="r", offset=size, shape=(records, stride))
    offset = 3 * sum(samples[:channel])
    status = np.ascontiguousarray(raw_bytes[:, offset : offset + 3 * samples[channel] : 3]).ravel()
    del raw_bytes
    raw = mne.io.RawArray(status[None, :], mne.create_info(["Status"], 512, "stim"), verbose="ERROR")
    events = mne.find_events(
        raw, consecutive="increasing", mask=255, uint_cast=True, shortest_event=1, verbose="ERROR"
    )
    return len(status), events[:, [0, 2]]


def index_training_timeline():
    """Index all stimulus and probe times in the raw recordings."""
    result = RESULTS / "study_a_training_timeline.npz"
    dataset = DATA / "dataset_2019"

    with np.load(RESULTS / "study_a_probe_links.npz") as file:
        anchors = file["trials"]
    verified = dataset / "verified_recordings.json"
    fingerprint = sha256(
        verified.read_bytes() + (RESULTS / "study_a_probe_links.npz").read_bytes()
    ).hexdigest()
    sources = {
        (int(p), int(s)): dataset / "eeg" / f"sub{p}_{s}.bdf" for p, s in np.unique(anchors[:, :2], axis=0)
    }
    built, boundary = [], []
    if result.exists():
        with np.load(result) as previous:
            if previous["fingerprint"].item() != fingerprint:
                raise ValueError("Recordings or probe links changed since the timeline was indexed")
            built, boundary = [previous["trials"]], [previous["status_events"]]
            if not np.isin(built[0][:, 7], [0, 1]).all():
                raise ValueError("The existing index has invalid probe flags")
    completed = set() if not built else {tuple(row) for row in np.unique(built[0][:, :2], axis=0)}
    if not completed.issubset(sources):
        raise ValueError("Unexpected source recording in partial training timeline")
    if completed == sources.keys():
        print(f"Loaded {len(built[0])} indexed stimulus events", flush=True)
        return
    trigger_set = [10, 11, 12, 13, 14, 20, 21]
    fields = [
        "person",
        "session",
        "task",
        "block",
        "behavior_row",
        "sample_512hz",
        "trigger",
        "probe_flag",
        "retained",
        "outer_fold",
        "valid_window",
    ]
    for (p, s), path in sources.items():
        if (p, s) in completed:
            continue
        length, events = bdf_low_byte_events(path)
        stimulus = np.isin(events[:, 1], trigger_set)
        activation, codes = events[stimulus].T
        author = loadmat(CODE / f"3data/urevent_matfile/{p}_{s}.mat")["mat"][:, 0]
        author_rows = np.flatnonzero(np.isin(author, trigger_set))
        np.testing.assert_array_equal(codes, author[author_rows])
        behavior = pd.read_csv(dataset / f"beh/beh_{p}_s{s}.csv")
        np.testing.assert_array_equal(behavior["task"].to_numpy() == "vs", codes >= 20)
        expected = anchors[(anchors[:, 0] == p) & (anchors[:, 1] == s)]
        official = expected[:, 4]
        np.testing.assert_array_equal(activation[official], expected[:, 7])
        np.testing.assert_array_equal(author_rows[official] + 1, expected[:, 3])
        assert (behavior.iloc[expected[:, 5]]["probe_on"] == 1).all()
        fold = np.unique(expected[:, 9])
        if len(fold) != 1:
            raise ValueError(f"Participant has multiple outer folds: {p}")
        rows = np.arange(len(activation))
        valid = (activation >= 205) & (activation + 514 < length)
        if not valid[official].all():
            raise ValueError(f"Retained trial crosses a BDF boundary: {path.name}")
        features = np.column_stack(
            (
                np.full(len(rows), p),
                np.full(len(rows), s),
                codes >= 20,
                behavior["count_block_seq"],
                rows,
                activation,
                codes,
                behavior["probe_on"].eq(1),
                np.isin(rows, official),
                np.full(len(rows), fold[0]),
                valid,
            )
        )
        rest = events[~stimulus]
        built.append(features.astype(np.int32))
        boundary.append(
            np.column_stack((np.full(len(rest), p), np.full(len(rest), s), rest)).astype(np.int32)
        )
        completed.add((p, s))
        temp = result.with_suffix(".tmp")
        with temp.open("wb") as file:
            np.savez_compressed(
                file,
                trials=np.concatenate(built),
                status_events=np.concatenate(boundary),
                fields=np.array(fields),
                status_fields=np.array(["person", "session", "sample", "code"]),
                fingerprint=fingerprint,
                complete=completed == sources.keys(),
            )
        temp.replace(result)
        if len(completed) % 5 == 0 or len(completed) == len(sources):
            print(f"Indexed {len(completed)}/{len(sources)} BDF files", flush=True)
    timeline = np.concatenate(built)
    np.testing.assert_equal(timeline[:, 8].sum(), len(anchors))
    print(
        f"Indexed {len(timeline)} task events, {timeline[:, 7].sum()} actual probe flags, "
        f"and {timeline[:, 8].sum()} fixed evaluation events",
        flush=True,
    )


def load(year):
    files = sorted((RESULTS / f"epochs_{year}").glob("*.npz"))
    inventory = event_inventory(year)
    expected = len(inventory)
    if len(files) != expected:
        raise ValueError(f"{year}: {len(files)}/{expected} prepared recordings")
    x, y, group, normalization_group = [], [], [], []
    for session_id, path in enumerate(files):
        with np.load(path) as d:
            x.append(d["eeg"])
            y.append(d["y"])
            group.append(np.full(len(y[-1]), int(path.stem[3:].split("_")[0])))
            if year == 2019:
                task = np.isin(np.asarray(inventory[path.stem])[:, 1], [20, 21])
                normalization_group.append(2 * session_id + task.astype(int))
            else:
                normalization_group.append(2 * session_id + d["task"].astype(int))
    return tuple(np.concatenate(field) for field in (x, y, group, normalization_group))


def normalized_by_session(x):
    lo = x.min(axis=(0, 2), keepdims=True)
    hi = x.max(axis=(0, 2), keepdims=True)
    return (x - lo) / np.maximum(hi - lo, np.finfo(np.float32).eps)


def model_factory(name):
    if name == "spatial_temporal":
        blocks = [
            nn.Conv2d(1, 8, (1, 64), padding="same"),
            nn.ReLU(),
            nn.BatchNorm2d(8, eps=0.001, momentum=0.01),
            nn.Conv2d(8, 16, (32, 1), groups=8),
            nn.ReLU(),
            nn.BatchNorm2d(16, eps=0.001, momentum=0.01),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.4),
            nn.Conv2d(16, 16, (16, 16), groups=16, padding="same"),
            nn.Conv2d(16, 16, 1),
            nn.ReLU(),
            nn.BatchNorm2d(16, eps=0.001, momentum=0.01),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.4),
            nn.Flatten(),
            nn.Linear(80, 2),
        ]
    elif name == "temporal_pool":
        blocks = [
            nn.Conv2d(1, 20, (1, 2)),
            nn.ReLU(),
            nn.Conv2d(20, 20, (32, 1)),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
        ]
        for _ in range(3):
            blocks += [nn.Conv2d(20, 20, (1, 2)), nn.ReLU(), nn.MaxPool2d((1, 2))]
        blocks += [
            nn.Flatten(),
            nn.Linear(200, 100),
            nn.ReLU(),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, 2),
        ]
    elif name == "channel_wavelet":
        blocks = []
        for before, after in zip((1, 16, 32), (16, 32, 32)):
            blocks += [
                nn.Conv2d(before, after, (3, 5), padding="same"),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.4),
            ]
        blocks += [
            nn.Flatten(),
            nn.Linear(768, 200),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(200, 50),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(50, 2),
        ]
    else:
        raise ValueError(f"Unknown encoder: {name}")
    model = nn.Sequential(*blocks).to(DEVICE)
    for layer in model:
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


def fit(name, x, y, predict, epochs, seed, state=None):
    torch.manual_seed(seed)
    model = model_factory(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7)
    weights = torch.tensor([1.0, 1.4 if name == "channel_wavelet" else 1.0], device=DEVICE)
    # Oversample the training fold only.
    labels = y.cpu().numpy()
    indices = [np.flatnonzero(labels == c) for c in (0, 1)]
    rng = np.random.RandomState(SEED)
    size = max(map(len, indices))
    repeats = [rng.choice(ids, size=size - len(ids), replace=True) for ids in indices]
    train = torch.as_tensor(np.concatenate((np.arange(len(y)), *repeats)), device=DEVICE)
    for _ in range(epochs):
        order = train[torch.randperm(len(train), device=DEVICE)]
        model.train()
        for idx in order.split(120):
            optimizer.zero_grad(set_to_none=True)
            loss = (F.cross_entropy(model(x[idx]), y[idx], reduction="none") * weights[y[idx]]).mean()
            loss.backward()
            optimizer.step()
            if name == "spatial_temporal":
                with torch.no_grad():
                    model[3].weight.renorm_(p=2, dim=0, maxnorm=1.0)
    model.eval()
    if state is not None:
        state.update({name: value.cpu() for name, value in model.state_dict().items()})
    with torch.no_grad():
        return [
            torch.cat([model(batch).softmax(dim=1) for batch in p.split(120)]).cpu().numpy() for p in predict
        ]


def fit_stacking(train_features, labels, test_features, seed, pair_groups=None, state=None):
    torch.manual_seed(seed)
    train = torch.as_tensor(np.concatenate(train_features, axis=1), device=DEVICE)
    test = torch.as_tensor(np.concatenate(test_features, axis=1), device=DEVICE)
    y = torch.as_tensor(labels, dtype=torch.long, device=DEVICE)
    model = nn.Sequential(
        nn.Linear(train.shape[1], 100),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(100, 20),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(20, 2),
    ).to(DEVICE)
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, eps=1e-7)
    if pair_groups is not None:
        rng = np.random.default_rng(seed)
        groups = [np.flatnonzero(pair_groups == k) for k in np.unique(pair_groups)]
        strata = [(rows[labels[rows] == 0], rows[labels[rows] == 1]) for rows in groups]
        strata = [(neg, pos) for neg, pos in strata if len(neg) and len(pos)]
    for _ in range(50):
        if pair_groups is not None:
            partners = np.full(len(y), -1)
            for neg, pos in strata:
                partners[neg] = rng.choice(pos, len(neg))
                partners[pos] = rng.choice(neg, len(pos))
            lookup = torch.as_tensor(partners, device=DEVICE)
        for rows in torch.randperm(len(y), device=DEVICE).split(200):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train[rows])
            loss = F.cross_entropy(logits, y[rows])
            if pair_groups is not None:
                matched = lookup[rows]
                valid = matched >= 0
                targets = model(train[matched[valid]])
                delta = (logits[valid, 1] - logits[valid, 0]) - (targets[:, 1] - targets[:, 0])
                signed = delta * (2 * y[rows[valid]] - 1)
                loss = loss + F.softplus(-signed).sum() / len(rows)
            loss.backward()
            optimizer.step()
    model.eval()
    if state is not None:
        state.update({name: value.cpu() for name, value in model.state_dict().items()})
    with torch.no_grad():
        return model(test).softmax(1)[:, 1].cpu().numpy()


def wavelet_inputs(x, group):
    times_ms = (np.arange(360, dtype=np.float32) - 102) * (1000 / 256)
    lags = np.arange(0, 257, 4, dtype=np.float32) * (1000 / 256)
    scales = np.geomspace(1, 2500, 300)[::10].astype(np.float32)
    t = (times_ms[None, None, :] - lags[None, :, None]) / scales[:, None, None]
    wavelets = (1 - 16 * t * t) * np.exp(-8 * t * t) * (1000 / 256) / np.sqrt(scales[:, None, None])
    kernels = torch.as_tensor(wavelets.reshape(-1, 360).T.copy(), device=DEVICE)
    for channel in range(32):
        signal = torch.as_tensor(x[:, channel], device=DEVICE) @ kernels
        signal = signal.reshape(len(x), 1, len(scales), len(lags))
        for person in np.unique(group):
            i = torch.as_tensor(np.flatnonzero(group == person), device=DEVICE)
            part = signal[i]
            vmin = part.amin(dim=(0, 1, 3), keepdim=True)
            vmax = part.amax(dim=(0, 1, 3), keepdim=True)
            signal[i] = (part - vmin) / (vmax - vmin).clamp_min(1e-12)
        yield signal[:, :, :, :64].contiguous()


def split(seed):
    people = np.arange(1, 31)
    np.random.RandomState(seed).shuffle(people)
    return people.reshape(5, 6)


def predictions(name, x, y, groups, normalization_group, epochs, splits, external=None):
    tx = torch.as_tensor(y, dtype=torch.long, device=DEVICE)
    target = None if external is None else external[0]
    if name != "channel_wavelet":
        if name == "temporal_pool":
            for p in np.unique(normalization_group):
                idx = normalization_group == p
                x[idx] = normalized_by_session(x[idx])
            if external is not None:
                for p in np.unique(external[3]):
                    idx = external[3] == p
                    target[idx] = normalized_by_session(target[idx])
        xx = torch.as_tensor(x[:, None, :, ::2].copy(), device=DEVICE)
        out = np.full(len(y), np.nan)
        for i, held in enumerate(splits):
            val = np.isin(groups, held)
            out[val] = fit(name, xx[~val], tx[~val], [xx[val]], epochs, SEED + i)[0][:, 1]
            print(name, "A fold", i + 1, "completed", flush=True)
        if external is not None:
            b = torch.as_tensor(target[:, None, :, ::2].copy(), device=DEVICE)
            bpred = fit(name, xx, tx, [b], epochs, SEED)[0][:, 1]
        else:
            bpred = None
        return out, bpred
    out = np.full(len(y), np.nan)
    full = np.ones(len(y), dtype=bool)
    validation = [np.isin(groups, g) for g in splits]
    train_features = [[] for _ in validation]
    val_features = [[] for _ in validation]
    full_features, b_features = [], []
    for ch, features in enumerate(wavelet_inputs(x, normalization_group), 1):
        for i, v in enumerate(validation):
            tr, va = fit(name, features[~v], tx[~v], [features[~v], features[v]], epochs, SEED + i)
            train_features[i].append(tr)
            val_features[i].append(va)
        if external is not None:
            if ch == 1:
                b_waves = iter(wavelet_inputs(target, external[3]))
            tr, b = fit(name, features, tx, [features, next(b_waves)], epochs, SEED)
            full_features.append(tr)
            b_features.append(b)
        print(name, "channel", ch, "completed", flush=True)
    for i, v in enumerate(validation):
        out[v] = fit_stacking(train_features[i], y[~v], val_features[i], SEED + i)
    return out, fit_stacking(full_features, y[full], b_features, SEED) if external is not None else None


def fit_offset_weights(source, z_train, labels, penalized=0):
    weight = torch.zeros(z_train.shape[1], dtype=z_train.dtype, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight], line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(source + z_train @ weight, labels)
        if penalized:
            loss = loss + weight[-penalized:].square().sum() / (2 * len(labels))
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach()


def report_membership(group, y):
    ordered = np.argsort(group, kind="stable")
    _, count = np.unique(group, return_counts=True)
    if count.max() > 2:
        raise ValueError("A report has more than two eligible trials")
    start = count.cumsum() - count
    members = np.column_stack((ordered[start], ordered[start + count - 1]))
    np.testing.assert_array_equal(y[members[:, 0]], y[members[:, 1]])
    # A singleton uses the same index for both positions.
    return members


def encode_window_views(x, encoders, positions):
    target_length = (x.shape[-1] - 1) * 25 // 32 + 1
    eeg = resample_poly(x, 25, 32, axis=-1, padtype="line")[..., :target_length]
    tensor = torch.as_tensor(eeg, device=DEVICE)
    tensor = tensor - tensor.mean(dim=-1, keepdim=True)
    tensor = (tensor / tensor.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)).clamp(-15, 15)
    patch = encoders[0].patch_size
    views = torch.cat((tensor[..., :patch], tensor[..., -patch:]))
    coordinate = positions.expand(len(views), -1, -1)
    result = []
    for model in encoders:
        tokens = model(views, coordinate)
        embedding = model.attention_pooling(tokens).reshape(2, len(x), -1).mean(0)
        result.append(embedding.cpu().numpy())
    return result


def fit_shared_projection(features, y, people, strata, held):
    source, labels, group = features[~held], y[~held], strata[~held]
    mixed = np.intersect1d(group[labels == 0], group[labels == 1])
    means, residuals = [], []
    for g in mixed:
        per_class = [source[(group == g) & (labels == c)] for c in (0, 1)]
        average = [value.mean(0) for value in per_class]
        means.append(average[1] - average[0])
        residuals.extend(value - center for value, center in zip(per_class, average))
    contrast = torch.stack(means).mean(0)
    residual = torch.cat(residuals)
    covariance = residual.T @ residual / len(residual)
    p = covariance.shape[0]
    people_count = len(np.unique(people[~held]))
    trace = covariance.trace()
    trace_square = covariance.square().sum()
    factor = 1.0 - 2.0 / p
    denominator = (people_count + factor) * (trace_square - trace.square() / p)
    shrinkage = ((factor * trace_square + trace.square()) / denominator).clamp(0.0, 1.0)
    shrunk = (1.0 - shrinkage) * covariance + shrinkage * (trace / p) * torch.eye(
        p, device=DEVICE, dtype=source.dtype
    )
    direction = torch.linalg.solve(shrunk, contrast)
    value = features @ direction
    center = value[~held].mean()
    scale = value[~held].std(correction=0).clamp_min(torch.finfo(value.dtype).eps)
    params = dict(
        direction=direction.cpu().tolist(),
        center=float(center.cpu()),
        scale=float(scale.cpu()),
        covariance_shrinkage=float(shrinkage.cpu()),
    )
    return ((value[held] - center) / scale)[:, None], params


def session_context(features, y, people, strata, held):
    """Separate the trial projection from its unlabeled session context."""
    projection, params = fit_shared_projection(features, y, people, strata, held)
    value = ((features @ features.new_tensor(params["direction"])) - params["center"]) / params["scale"]
    group, first, membership = np.unique(strata, return_index=True, return_inverse=True)
    centers = torch.stack([value[strata == key].mean() for key in group])
    source_groups = ~held[first]
    for task in (0, 1):
        task_groups = group % 2 == task
        centers[task_groups] -= centers[task_groups & source_groups].mean()
    return projection, centers[membership[held], None]


def trial_probe_pairs(y, people, strata, groups):
    """Link each report to its stimulus pair and content code."""
    with np.load(RESULTS / "study_a_probe_links.npz") as probes:
        trials = probes["trials"]
    np.testing.assert_array_equal(trials[:, [0, 2, 8]], np.column_stack((people, strata % 2, y)))
    np.testing.assert_array_equal(trials[:, 9], np.argmax(groups, axis=0))
    trigger = np.empty(len(y), dtype=np.int32)
    content = np.empty(len(y), dtype=np.int32)
    for person, session in np.unique(trials[:, :2], axis=0):
        keep = (trials[:, 0] == person) & (trials[:, 1] == session)
        events = loadmat(CODE / f"3data/urevent_matfile/{person}_{session}.mat")["mat"][:, 0]
        trigger[keep] = events[trials[keep, 3] - 1]
        behavior = pd.read_csv(DATA / f"dataset_2019/beh/beh_{person}_s{session}.csv")
        rows = behavior.iloc[trials[keep, 5]]
        assert (rows["probe_on"] == 1).all()
        content[keep] = pd.to_numeric(rows["resp_probe_content"]).to_numpy(dtype=np.int32)
    np.testing.assert_array_equal(trigger >= 20, strata % 2)
    _, report = np.unique(trials[:, [0, 1, 2, 5]], axis=0, return_inverse=True)
    pairs = report_membership(report, y)
    members = np.take_along_axis(pairs, np.argsort(trials[pairs, 7], axis=1, kind="stable"), axis=1)
    early, late = members.T
    np.testing.assert_array_equal(content[early], content[late])
    np.testing.assert_array_equal(np.isin(content, [3, 5]), y)
    assert np.isin(content, [1, 2, 3, 5]).all()
    signature = np.column_stack((early != late, trigger[early], trigger[late]))
    _, signature_id = np.unique(signature, axis=0, return_inverse=True)
    cells = (strata[early] % 2) * 2 + y[early]
    return members, signature_id, cells, np.isin(content[early], [2, 5]), trials[:, 9]


def probe_nll(probabilities, labels):
    eps = torch.finfo(probabilities.dtype).eps
    return F.binary_cross_entropy(probabilities.clamp(eps, 1 - eps), labels)


def subtype_conditional(logit, signature, observed, train):
    """Fit a subtype logit conditional on the stimulus."""
    actual = observed[train]
    overall = ((actual.sum() + 0.5) / (len(actual) + 1)).logit()
    intercept = torch.ones_like(logit) * overall
    center = torch.ones_like(logit) * logit[train].mean()
    for key in np.unique(signature[train]):
        block = signature == key
        known = block & train
        count = int(known.sum())
        intercept[block] = ((observed[known].sum() + 0.5) / (count + 1)).logit()
        center[block] = logit[known].mean()
    centered = logit - center
    (slope,) = fit_offset_weights(intercept[train], centered[train, None], actual)
    return intercept, center, slope


def fit_probe_subtypes(
    source, test, z_train, z_test, labels, members, signature, cells, observed, source_groups
):
    """Use subtype information only where it improves held-out likelihood."""
    anchors = members[:, 0]
    report_logit = source[members].mean(1)
    y = labels[anchors]
    observed = torch.as_tensor(observed, dtype=source.dtype, device=source.device)
    active = np.zeros(len(members), dtype=bool)
    subtype_intercept = torch.zeros_like(report_logit)
    subtype_slope = torch.zeros_like(report_logit)
    details = {}
    for cell in np.unique(cells):
        select = cells == cell
        logit, observed_cell = report_logit[select], observed[select]
        signatures, group = signature[select], source_groups[anchors[select]]
        control, fitted = torch.empty_like(logit), torch.empty_like(logit)
        for held in np.unique(group):
            train = group != held
            intercept, center, slope = subtype_conditional(logit, signatures, observed_cell, train)
            control[~train] = intercept[~train]
            fitted[~train] = intercept[~train] + slope * (logit[~train] - center[~train])
        null_loss = float(F.binary_cross_entropy_with_logits(control, observed_cell).cpu())
        model_loss = float(F.binary_cross_entropy_with_logits(fitted, observed_cell).cpu())
        info = dict(
            reports=int(select.sum()),
            null_nll=null_loss,
            fitted_nll=model_loss,
            enabled=model_loss < null_loss,
        )
        if info["enabled"]:
            intercept, center, slope = subtype_conditional(
                logit, signatures, observed_cell, np.ones(len(logit), dtype=bool)
            )
            subtype_intercept[select] = intercept - slope * center
            subtype_slope[select] = slope
            active[select] = True
            info["slope"] = float(slope.cpu())
        details[str(cell)] = info
    output = test.sigmoid().cpu().numpy()
    diagnostics = dict(subtype_cells=details, enabled=bool(active.any()))
    if not active.any():
        return {key: output for key in ("subtypes", "binary")}, diagnostics
    diagnostics["coefficients"] = coefficients = {}
    predictions = {}
    for name in ("subtypes", "binary"):
        beta = source.new_zeros(1, requires_grad=True)
        optimizer = torch.optim.LBFGS([beta], line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            logits = (source + z_train @ beta)[members]
            loss = probe_nll(logits.sigmoid().mean(1), y)
            if name == "subtypes":
                subtype = subtype_intercept[active] + subtype_slope[active] * logits[active].mean(1)
                loss = loss + F.binary_cross_entropy_with_logits(
                    subtype, observed[active], reduction="sum"
                ) / len(y)
            loss.backward()
            return loss

        optimizer.step(closure)
        coefficients[name] = float(beta.detach().cpu().item())
        predictions[name] = (test + z_test @ beta.detach()).sigmoid().cpu().numpy()
    return predictions, diagnostics


def ordinary_stimulus_mask(timeline):

    probe = timeline[:, 7].astype(bool)
    near = probe.copy()
    same = np.all(timeline[1:, :4] == timeline[:-1, :4], axis=1)
    near[1:] |= same & probe[:-1]
    near[:-1] |= same & probe[1:]
    ordinary = (
        ~near & (timeline[:, 8] == 0) & (timeline[:, 10] == 1) & np.isin(timeline[:, 6], [10, 14, 20, 21])
    )
    if ordinary.sum() != 35018:
        raise ValueError(f"Expected 35,018 eligible stimuli, found {ordinary.sum():,}")
    return ordinary


def ordinary_a_behavior(timeline):

    frames = sha256()
    latency = np.full(len(timeline), np.nan)
    accuracy = np.full(len(timeline), np.nan)
    for person, session in np.unique(timeline[:, :2], axis=0):
        keep = (timeline[:, 0] == person) & (timeline[:, 1] == session)
        rows = timeline[keep]
        data = (DATA / f"dataset_2019/beh/beh_{person}_s{session}.csv").read_bytes()
        frames.update(data)
        frame = pd.read_csv(BytesIO(data))
        np.testing.assert_array_equal(rows[:, 4], np.arange(len(frame)))
        np.testing.assert_array_equal(rows[:, 2], frame["task"].eq("vs"))
        np.testing.assert_array_equal(rows[:, 3], frame["count_block_seq"])
        np.testing.assert_array_equal(rows[:, 7], frame["probe_on"].eq(1))
        latency[keep] = pd.to_numeric(frame["rt"], errors="coerce").to_numpy(dtype=float) / 1000
        accuracy[keep] = pd.to_numeric(frame["acc"], errors="coerce").to_numpy(dtype=float)
    return latency, accuracy, ordinary_stimulus_mask(timeline), frames.hexdigest()


def base_logits(native, axis, context, labels, strata, train, valid, probes):
    """Fit offsets on the training participants and apply them to the held-out group."""
    base = torch.as_tensor(native, device=axis.device).logit(eps=np.finfo(native.dtype).eps)
    gamma = fit_offset_weights(base[train], axis[train], labels[train])
    base = base + axis @ gamma
    contrast = axis.new_tensor(strata % 2 - 0.5)[:, None]
    task = fit_offset_weights(base[train], contrast[train], labels[train])
    base = base + contrast @ task
    signed = gamma * context
    scale = signed[train].std(correction=0).clamp_min(torch.finfo(signed.dtype).eps)
    delta = fit_offset_weights(base[train], signed[train] / scale, labels[train])
    base = base + (signed / scale) @ delta

    members, signature, cells, observed, trial_fold = probes
    use = train[members[:, 0]]
    if any(
        np.unique(trial_fold[members[use & (cells == cell), 0]]).size < 2 for cell in np.unique(cells[use])
    ):
        raise ValueError("An observed subtype lacks two source participant groups")
    local = np.cumsum(train) - 1
    _, info = fit_probe_subtypes(
        base[train],
        base[valid],
        axis[train],
        axis[valid],
        labels[train],
        local[members[use]],
        signature[use],
        cells[use],
        observed[use],
        trial_fold[train],
    )
    beta = axis.new_tensor([info.get("coefficients", {}).get("subtypes", 0.0)])
    result = base + axis @ beta if info["enabled"] else base
    return result, dict(
        coefficient=gamma.tolist(), task=task.item(), context=delta.item(), context_scale=scale.item(), **info
    )


def standalone_probe_loss(signed_logits, average_windows=False):
    log_correct = F.logsigmoid(signed_logits)
    if average_windows:
        return -log_correct.mean(1)
    return np.log(2.0) - log_correct.logsumexp(1)
