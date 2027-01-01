"""Read causal, frozen WanderEEG evidence on the independent SART recording."""

from pathlib import Path
import os, sys, json, shutil

HERE = Path(__file__).resolve().parent
from protocol import DATA, CACHE, DETECTION, DEV

MODEL = DETECTION / "model"
ASSETS = Path(os.getenv("WANDEREEG_UPSTREAM", DETECTION / "upstream"))
CACHE.mkdir(parents=True, exist_ok=True)
for k in (
    "HF_HOME",
    "MPLCONFIGDIR",
    "MNE_HOME",
    "TORCH_HOME",
    "NUMBA_CACHE_DIR",
    "HF_MODULES_CACHE",
):
    os.environ[k] = str(CACHE / k)

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(MODEL))
import numpy as np, pandas as pd, mne, torch
from scipy.io import loadmat
from scipy.signal import butter, sosfilt, resample_poly
import backbone as net

# Isolate transformer cache and resolve the pinned loader against the local assets only.
from importlib.util import spec_from_file_location, module_from_spec

folder = CACHE / "frozen/model"
folder.mkdir(exist_ok=True, parents=True)
shutil.copyfile(MODEL / "representation.py", folder / "representation.py")
spec = spec_from_file_location("frozen_reve", folder / "representation.py")
rep = module_from_spec(spec)
spec.loader.exec_module(rep)
for name in rep.SHA256:
    p = folder.parent / "upstream/REVE" / name
    if not p.exists() and (ASSETS / "REVE" / name).is_file():
        p.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ASSETS / "REVE" / name, p)
torch.manual_seed(36)
net.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
names = loadmat(
    ASSETS / "MW_EEG_CNN/code_matlab/pars_stfeats.mat", simplify_cells=True
)["chans"].tolist()
model, pos = rep.load_window_encoder(names)
model = model.to(net.DEVICE)
pos = pos.to(net.DEVICE)
params = json.loads((MODEL / "base.json").read_text())
data = DATA.parent
sos = butter(4, [0.5, 40], fs=512, btype="bandpass", output="sos")


def extract(p):
    d = pd.read_csv(data / f"beh/beh_{p}_sart.csv")
    ch = ["A" + str(i) for i in range(1, 33)]
    raw = mne.io.read_raw_bdf(
        data / f"eeg/sub{p}.bdf", include=ch + ["Status"], preload=False, verbose=False
    )
    assert raw.info["sfreq"] == 512
    events = mne.find_events(
        raw, mask=255, uint_cast=True, shortest_event=1, verbose=False
    )
    events = events[np.isin(events[:, 2], [33, 44])]
    np.testing.assert_array_equal(events[:, 2], d.trigger)
    t = events[:, 0]
    assert np.diff(t).min() > 2.1 * 512 and d["resp.rt"].max() < 2.1
    start = t[0] - 512 * 6
    x = raw.get_data(picks=ch, start=start, stop=t[-1] + 516)
    raw.close()
    x -= x.mean(0)
    x = sosfilt(sos, x)
    x = x[:, (t - start - 205)[:, None] + np.arange(720)].transpose(1, 0, 2)
    x = resample_poly(x, 1, 2, axis=-1)
    x = ((x - x[:, :, 51:103].mean(axis=2, keepdims=True)) * 1e6).astype("float32")
    np.save(CACHE / "signals" / f"{p}.npy", x, allow_pickle=False)
    with torch.inference_mode():
        emb = np.vstack(
            [
                net.encode_window_views(x[j : j + 32], [model], pos)[0]
                for j in range(0, len(d), 32)
            ]
        )
    axes = np.stack(
        [
            (emb @ c["direction"] - c["center"])
            / c["scale"]
            * (c["coefficient"][0] + c["content"])
            for c in params
        ],
        axis=1,
    )
    assert np.isfinite(axes).all()
    np.savez(CACHE / f"{p}.npz", axes=axes, t=t / 512, embedding=emb)
    print(p, len(t), flush=True)

    ms = (2 * np.arange(360) - 205) * 1000 / 512
    for key, regions in [
        (
            "erp",
            ["Fz FC1 FC2 Cz", "Cz CP1 CP2 Pz", "P3 Pz P4 O1 Oz O2", "Fp1 Fp2 AF3 AF4"],
        ),
        (
            "motor",
            [
                "C3",
                "C4",
                "FC1",
                "FC2",
                "CP1",
                "CP2",
                "Fz FC1 FC2 Cz",
                "Fp1 Fp2 AF3 AF4",
            ],
        ),
    ]:
        index = [[names.index(c) for c in region.split()] for region in regions]
        erp = np.stack([x[:, ii].mean(1) for ii in index], 1)
        assert np.isfinite(erp).all()
        np.savez(CACHE / key / f"{p}.npz", ms=ms, erp=erp, t=t)


if __name__ == "__main__":
    for name in ("erp", "motor", "signals"):
        (CACHE / name).mkdir(exist_ok=True)
    for p in DEV:
        if (
            "--force" in sys.argv
            or not (CACHE / "signals" / f"{p}.npy").is_file()
            or not all((CACHE / q / f"{p}.npz").exists() for q in ("", "erp", "motor"))
        ):
            extract(p)
    from protocol import dataset

    print("Prepared", len(dataset()), "development windows")
