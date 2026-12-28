"""Run WanderEEG on the held-out participants in Study A."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from safetensors.torch import load_file
from scipy.io import loadmat
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from torch import nn

from model import WanderEEGReadout
from model import backbone as net
from model.correction import correct
from model.transport import donor_bank

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net.DEVICE = DEVICE


def fusion_head():
    return nn.Sequential(
        nn.Linear(64, 100),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(100, 20),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(20, 2),
    ).to(DEVICE)


def load_state(module, weights, name):
    prefix = name + "."
    module.load_state_dict({k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)})
    return module.eval()


def inputs(work):
    store = work / "results/groningen"
    links = np.load(store / "study_a_probe_links.npz")["trials"]
    if (
        hashlib.sha256(links.tobytes()).hexdigest()
        != "10110e90e1f97d5456598ff8be55d0a6208b0eb1c93696173ce9b901659ae269"
    ):
        raise ValueError("Unexpected Study A event order")
    names = loadmat(work / "upstream/MW_EEG_CNN/code_matlab/pars_stfeats.mat", simplify_cells=True)[
        "chans"
    ].tolist()
    eeg = np.empty((len(links), 32, 360), np.float32)
    i = 0
    for file in sorted((store / "epochs_2019").glob("*.npz")):
        with np.load(file) as v:
            j = i + len(v["sample"])
            np.testing.assert_array_equal(v["sample"], links[i:j, 7])
            eeg[i:j] = v["eeg"]
            i = j
    if i != len(eeg) or not np.isfinite(eeg).all():
        raise ValueError("Study A windows are missing or incomplete")
    return eeg, links, names


def base_logits(native, embedding, fold, task, recording):
    config = json.loads((ROOT / "model/base.json").read_text("utf8"))
    key, first, idx = np.unique(2 * recording + task, return_index=True, return_inverse=True)
    eta = np.zeros(len(task))
    for f, coef in enumerate(config):
        held = fold == f
        axis = (embedding @ coef["direction"] - coef["center"]) / coef["scale"]
        centers = np.bincount(idx, weights=axis) / np.bincount(idx)
        for t in (0, 1):
            same = key % 2 == t
            centers[same] -= centers[same & ~held[first]].mean()
        gamma = coef["coefficient"][0]
        context = centers[idx] * gamma / coef["context_scale"]
        match = np.clip(native[held], np.finfo(float).eps, 1 - np.finfo(float).eps)
        eta[held] = (
            logit(match)
            + gamma * axis[held]
            + coef["task"] * (task[held] - 0.5)
            + coef["context"] * context[held]
            + coef["content"] * axis[held]
        )
    return eta


def pair_offsets(embedding, design, native, recording):
    """Evaluate source projections without target labels."""
    config = json.loads((ROOT / "model/projections.json").read_text("utf8"))
    task, fold = design[:, 2], design[:, 9]
    group, first, idx = np.unique(2 * recording + task, return_index=True, return_inverse=True)
    results = {}
    for k, cfg in config.items():
        held = ~np.isin(fold, list(map(int, k)))
        axis = (embedding @ cfg["direction"] - cfg["center"]) / cfg["scale"]
        centers = np.bincount(idx, weights=axis) / np.bincount(idx)
        for kind in (0, 1):
            same = group % 2 == kind
            centers[same] -= centers[same & ~held[first]].mean()
        gamma = cfg["coefficient"][0]
        v = np.full(len(fold), np.nan)
        eps = np.finfo(float).eps
        v[held] = (
            logit(np.clip(native[k], eps, 1 - eps))
            + gamma * axis[held]
            + cfg["task"] * (task[held] - 0.5)
            + cfg["context"] * gamma * centers[idx[held]] / cfg["context_scale"]
            + cfg["content"] * axis[held]
        )
        results[k] = v
    return results


@torch.inference_mode()
def infer(x, design, names, cache, bank):
    fold, task = design[:, 9], design[:, 2]
    recording = np.r_[0, np.any(design[1:, :2] != design[:-1, :2], axis=1).cumsum()]
    weights = load_file(ROOT / "model/networks.safetensors")
    native = np.empty(len(fold))
    pools, channels, single, hidden, tree = {}, {}, {}, {}, {}
    stack = fusion_head()
    source_weights = load_file(ROOT / "model/support.safetensors")
    source = {}
    for n in range(1, 5):
        for excluded in itertools.combinations(range(5), n):
            src = tuple(k for k in range(5) if k not in excluded)
            key = "".join(map(str, src))
            ix = np.isin(fold, excluded)
            rows = torch.tensor(cache["held_" + key], device=DEVICE)
            if rows.shape != (int(ix.sum()), 64):
                raise ValueError(f"Channel shape mismatch for {key}")
            if n == 1:
                pred = load_state(stack, weights, f"fusion.{excluded[0]}")(rows)
                native[ix] = pred.softmax(1)[:, 1].cpu().numpy()
            elif n == 2:
                block = np.full((len(fold), 3), np.nan)
                eps = np.finfo(float).eps
                block[ix, 0] = logit(np.clip(cache["prior_" + key], eps, 1 - eps))
                for kind in range(2):
                    logits = []
                    for j in range(3):
                        out = load_state(stack, weights, f"pool.{key}.{kind}.{j}")(rows).double()
                        logits.append(out[:, 1] - out[:, 0])
                    block[ix, kind + 1] = torch.stack(logits).mean(0).cpu().numpy()
                pools[key] = block
            else:
                source[key] = (
                    load_state(stack, source_weights, key)(rows)
                    .softmax(1)[:, 1]
                    .cpu()
                    .numpy()
                    .astype(float)
                )
                p = np.full((len(fold), 32), np.nan)
                p[ix] = rows[:, 1::2].cpu().numpy()
                if n == 3:
                    channels[src] = p
                else:
                    single[src[0]] = p
    eta = base_logits(native, cache["embedding"].astype(float), fold, task, recording)
    eeg = torch.as_tensor(x[:, None, :, ::2].copy(), device=DEVICE)
    model = net.model_factory("spatial_temporal")
    for pair in itertools.combinations(range(5), 2):
        label = "".join(map(str, pair))
        for name, group in (("encoder", hidden), ("tree", tree)):
            batches = []
            for b in (0, 1):
                module = load_state(model, weights, f"{name}.{label}.{b}")
                branch = module[:-1] if name == "encoder" else module
                batches.append(torch.cat([branch(v) for v in eeg.split(120)]))
            group[pair] = torch.stack(batches)
    readout = WanderEEGReadout(design, names)
    core = readout.forward(x, eta, hidden, tree, channels, single, pools)
    offsets = pair_offsets(cache["embedding"].astype(float), design, source, recording)
    prediction = correct(x, design, names, core, cache, source, offsets, logit(native), bank)
    return prediction, expit(eta)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--workspace", type=Path, default=ROOT, help="Root with preprocessed Study A and upstream assets"
    )
    cli.add_argument("--inputs", type=Path, help="Fold features (default: .local/rebuilt/signals.npz)")
    cli.add_argument("--save", type=Path, help="Also save computed probabilities in a separate .npz file")
    args = cli.parse_args()
    work = args.workspace.resolve()
    file = args.inputs or work / ".local/rebuilt/signals.npz"
    if not file.is_file():
        cli.error(f"Missing {file}. Run python tools/prepare.py --rebuild-inputs or set --inputs.")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    print("Inference device:", torch.cuda.get_device_name() if DEVICE.type == "cuda" else "CPU", flush=True)
    x, links, names = inputs(work)
    design = np.zeros_like(links)
    design[:, [0, 1, 2, 9]] = links[:, [0, 1, 2, 9]]
    with np.load(file, allow_pickle=False) as cache:
        prediction, base = infer(x, design, names, cache, donor_bank(links))

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save, probability=prediction, base=base)
    scores = ROOT / "results/predictions.csv"
    header = scores.open(encoding="utf8").readline().strip().split(",")
    expected = np.loadtxt(
        scores, delimiter=",", skiprows=1, usecols=[header.index("Base"), header.index("WanderEEG")]
    )
    pred = prediction > 0.5
    error = np.abs(prediction - expected[:, 1])
    y = links[:, 8].astype(bool)
    tp, tn, fp, fn = [int(v.sum()) for v in (pred & y, ~pred & ~y, pred & ~y, ~pred & y)]
    info = dict(
        n=len(y),
        device=str(DEVICE),
        max_base_error=float(abs(base - expected[:, 0]).max()),
        max_score_error=float(error.max()),
        different_decisions=int((pred != (expected[:, 1] > 0.5)).sum()),
        TP=tp,
        TN=tn,
        FP=fp,
        FN=fn,
        Accuracy=(tp + tn) / len(y),
        BA=(tp / (tp + fn) + tn / (tn + fp)) / 2,
        AUROC=float(roc_auc_score(y, prediction)),
        Precision=tp / (tp + fp),
        Recall=tp / (tp + fn),
        F1=2 * tp / (2 * tp + fp + fn),
    )
    print(json.dumps(info, indent=2))
    if info["different_decisions"] or max(info["max_score_error"], info["max_base_error"]) > 1e-7:
        raise ValueError("Predictions differ from results/predictions.csv (score tolerance 1e-7).")
    check = work / ".local/metrics.json"
    check.parent.mkdir(exist_ok=True)
    check.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
