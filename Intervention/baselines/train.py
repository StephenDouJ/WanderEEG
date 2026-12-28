"""Official model ports into P1. One process per method, one output per participant."""

import os, sys, random, math, time, ast, hashlib
from pathlib import Path
from types import SimpleNamespace

DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(DIR.parent))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, pandas as pd
from protocol import dataset, DEV, DATA, CACHE

SRC = CACHE / "src"
from model.common import allocate


def samples(d):
    samples = []
    dist = []
    for p, g in d.groupby("person", sort=False):
        assert p in DEV
        data = pd.read_csv(DATA / f"beh_{p}_sart.csv", usecols=["trigger", "resp.corr", "resp.rt"])
        with np.load(CACHE / f"{p}.npz") as z:
            axes = z["axes"]
        ng = data.trigger.values == 33
        bad = data["resp.corr"].values == 0
        rt = data["resp.rt"].values
        for row in g.itertuples():
            j = row.idx
            s = slice(j - 9, j)
            run = 8 - np.flatnonzero(ng[s])[0]
            assert run in range(9) and ng[s].sum() == 1
            common = np.tile(
                [
                    run,
                    row.go_mean,
                    row.go_var,
                    row.go_diff,
                    row.go_dev,
                    row.miss,
                    row.last_err,
                    row.history,
                    row.level,
                    row.recent,
                    row.slope,
                    row.shift,
                    row.variation,
                ],
                (9, 1),
            )
            x = np.c_[axes[s], ng[s], bad[s], np.isfinite(rt[s]), np.nan_to_num(rt[s]), common]
            samples.append(x)
            # Only training targets for TLS, never included in x.
            loc = np.flatnonzero(ng[j : j + 9] & bad[j : j + 9])
            assert row.y == int(len(loc) > 0)
            dist.append(loc[0] + 1 if len(loc) else np.inf)
    assert d.equals(d.sort_values(["person", "idx"]))
    X = np.stack(samples).astype(np.float32)
    assert X.shape == (912, 9, 22) and np.isfinite(X).all()
    return X, np.array(dist)


def load_rf():
    # Extract precisely the published model and pipeline, skipping cluster I/O and unrelated classifiers.
    script = SRC / "ROAMM/scripts/train_mw_icml.py"
    tree = ast.parse(script.read_text(encoding="utf8"))
    ns = {}

    def run(node):
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(script), "exec"), ns)

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            run(node)
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("pca_variance", "base_models")
        ):
            run(node)
    node = next(
        z
        for z in ast.walk(tree)
        if isinstance(z, ast.Assign)
        and isinstance(z.targets[0], ast.Name)
        and z.targets[0].id == "pipe"
    )
    ns["clf"] = ns["clone"](ns["base_models"]["random_forest"]).set_params(
        n_jobs=3, random_state=36
    )
    run(node)
    return ns["pipe"]


def setup(name, dim):
    global torch, device
    import torch

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name in ["TLS-GRU", "GRU-CE"]:
        sys.path.insert(0, str(SRC / "tls"))
        from tls.models.encoders import GRUNet
        from tls.data.utils import q_exp_param

        return lambda: GRUNet(dim, 32, 1, 2, embedding_layer=torch.nn.Linear), q_exp_param
    if name == "EEG-Deformer":
        sys.path.insert(0, str(SRC / "EEG-Deformer/models"))
        from EEGDeformer import Deformer

        return lambda: Deformer(
            num_chan=dim,
            num_time=9,
            temporal_kernel=3,
            num_kernel=16,
            num_classes=2,
            depth=1,
            heads=2,
            dim_head=4,
            mlp_dim=16,
            dropout=0.2,
        ), None
    repo = SRC / ("Medformer" if name == "Medformer" else "Time-Series-Library")
    sys.path[:0] = [str(repo), str(repo / "models")]
    cfg = SimpleNamespace(
        task_name="classification",
        seq_len=9,
        pred_len=0,
        label_len=0,
        enc_in=dim,
        c_out=dim,
        d_model=32,
        d_ff=64,
        n_heads=4,
        activation="gelu",
        e_layers=1,
        num_class=2,
        dropout=0.2,
        output_attention=False,
        single_channel=False,
        no_inter_attn=False,
        patch_len_list="1,3,5",
        augmentations="none",
        embed="timeF",
        freq="h",
        top_k=2,
        num_kernels=3,
    )
    if name == "Medformer":
        # Upstream assumes even seq_len in its sinusoid table. Trim the last unpaired cosine.
        import layers.Embed as emb

        class OddPE(emb.PositionalEmbedding):
            def __init__(self, d_model, max_len=5000):
                torch.nn.Module.__init__(self)
                phase = torch.arange(max_len).float()[:, None] * torch.exp(
                    torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
                )
                table = torch.zeros(max_len, d_model)
                table[:, 0::2] = phase.sin()
                table[:, 1::2] = phase[:, : d_model // 2].cos()
                self.register_buffer("pe", table.unsqueeze(0))

        emb.PositionalEmbedding = OddPE
        from Medformer import Model
    elif name == "TimesNet":
        from TimesNet import Model
    else:
        raise ValueError(name)
    return lambda: Model(cfg), None


def netfit(name, factory, xtrain, xtest, target):
    random.seed(36)
    np.random.seed(36)
    torch.manual_seed(36)
    model = factory().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    mu = xtrain.mean((0, 1), dtype="float64")
    sd = xtrain.std((0, 1), dtype="float64").clip(1e-6)

    def features(x):
        return torch.tensor(np.clip((x - mu) / sd, -6, 6), device=device, dtype=torch.float32)

    tr = features(xtrain)
    te = features(xtest)
    y = torch.tensor(target, device=device, dtype=torch.float32)

    def forward(u):
        if name.startswith(("GRU", "TLS")):
            return model(u)[:, -1]
        if name == "EEG-Deformer":
            return model(u.transpose(1, 2))
        return model(u, u.new_ones(u.shape[:2]), None, None)

    lossfn = torch.nn.BCEWithLogitsLoss()
    for epoch in range(20):
        model.train()
        for ix in torch.randperm(len(tr), device=device).split(64):
            opt.zero_grad(set_to_none=True)
            out = forward(tr[ix])
            loss = lossfn(out[:, 1] - out[:, 0], y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.inference_mode():

        def pred(x):
            # TimesNet's period search averages over the batch. Never share test windows.
            size = 1 if name == "TimesNet" else 128
            return (
                torch.cat([forward(t) for t in x.split(size)])
                .softmax(1)[:, 1]
                .double()
                .cpu()
                .numpy()
            )

        return pred(tr), pred(te), loss.item()


def train(name, width):
    d = dataset()
    X, dist = samples(d)
    if width > 22:
        from features import augment

        X = augment(X, d, width)
    truth = d.y.values
    pid = d.person.values
    if name == "ROAMM-RF":
        from sklearn.base import clone

        pipeline = load_rf()
    else:
        factory, q = setup(name, X.shape[-1])
    dest = CACHE / "runs" / str(width) / name
    dest.mkdir(exist_ok=True, parents=True)
    signature = hashlib.sha256(
        Path(__file__).read_bytes() + X.tobytes() + truth.tobytes() + dist.tobytes() + name.encode()
    ).hexdigest()
    start = time.time()
    for p in DEV:
        file = dest / f"{p}.npz"
        if file.exists():
            with np.load(file) as old:
                if str(old["signature"]) == signature:
                    continue
        j = pid == p
        i = ~j
        if name == "ROAMM-RF":
            tr = X[i].reshape(i.sum(), -1)
            te = X[j].reshape(j.sum(), -1)
            model = clone(pipeline).fit(tr, truth[i])
            ref = model.predict_proba(tr)[:, 1]
            s = model.predict_proba(te)[:, 1]
            loss = -1.0
        else:
            target = truth[i]
            if name == "TLS-GRU":
                target = np.array(
                    [q(t, h_true=9, h_min=1, h_max=10, delta_h=1, gamma=0.1) for t in dist[i]]
                )
                assert ((target > 0) == (truth[i] > 0)).all()
            ref, s, loss = netfit(name, factory, X[i], X[j], target)
        assert np.isfinite(s).all() and np.isfinite(ref).all() and np.isfinite(loss)
        acts = np.stack([allocate(ref, s, b, "dp") for b in (10, 20, 30)])
        np.savez(
            file,
            ref=ref,
            score=s,
            actions=acts,
            loss=loss,
            idx=d.idx.values[j],
            signature=signature,
        )
        print(name, p, "seconds", round(time.time() - start, 2), flush=True)
    print("DONE", name, flush=True)


if __name__ == "__main__":
    from sources import ensure

    ensure()
    train(sys.argv[1], int(sys.argv[2]))
