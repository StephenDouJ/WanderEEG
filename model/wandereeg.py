"""Task-specific corrections to the shared EEG log odds."""

from pathlib import Path
from itertools import combinations
import json
import numpy as np
from scipy.special import expit
import torch

ROUTES = ("direction", "voltage", "power", "bands", "spatial_alpha", "spatial_spectrum")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def alpha_quadrants(voltage, rate):
    """Compute the directional alpha contrast along the two electrode paths."""

    samples, sites = voltage.shape[-1], voltage.shape[-2]
    if sites % 2 != 1:
        raise ValueError("Directional spectrum needs an odd-length path")
    time = torch.fft.rfftfreq(samples, 1 / rate, device=voltage.device, dtype=voltage.dtype)
    alpha = (time >= 8.5) & (time <= 12)
    taper = torch.hann_window(samples, periodic=False, device=voltage.device, dtype=voltage.dtype)
    spectra = torch.fft.rfft((voltage - voltage.mean(-1, keepdim=True)) * taper)[..., alpha]
    spatial = torch.fft.fft(spectra, dim=-2).abs().square()
    k = torch.fft.fftfreq(sites, device=voltage.device)
    forward = spatial[..., k < 0, :].sum(dim=(-2, -1))
    backward = spatial[..., k > 0, :].sum(dim=(-2, -1))
    strength = forward + backward
    tiny = torch.finfo(voltage.dtype).tiny
    return (backward - forward) / strength.clamp_min(tiny), strength.clamp_min(tiny).log()


def probe_log_powers(waveforms, window, masks):
    x = waveforms.to(window.dtype)
    return tapered_probe_log_powers((x - x.mean(-1, keepdim=True)) * window, masks)


def tapered_probe_log_powers(tapered, masks):
    power = torch.fft.rfft(tapered).abs().square()
    band_power = torch.stack([power[..., mask].mean(-1) for mask in masks], dim=-1)
    return band_power.clamp_min(torch.finfo(power.dtype).tiny).log()


def key(ids):
    return "".join(map(str, ids))


def route_mean(ids, values):
    return torch.stack([values[p] for p in combinations(ids, 2)]).mean(0)


class WanderEEGReadout:
    """Task-specific corrections for participant-disjoint folds.

    links[:, 2] encodes SART (0) or visual search (1). links[:, 9] holds the fold.
    Channel names follow the EEG array order.
    """

    def __init__(self, links, names):
        self.w = json.loads(Path(__file__).with_name("readouts.json").read_text("utf8"))
        self.fold = np.asarray(links[:, 9], int)
        self.vs = links[:, 2] == 1
        if not np.isin(links[:, 2], [0, 1]).all() or not np.isin(self.fold, range(5)).all():
            raise ValueError("Study A requires tasks 0/1 and outer folds 0 to 4.")
        self.direction_mask = np.zeros(len(links), bool)
        self.lanes = [
            [names.index(s) for s in line.split()]
            for line in ("O1 PO3 P3 CP1 C3 FC1 F3", "O2 PO4 P4 CP2 C4 FC2 F4")
        ]
        for tag in self.w["direction"]:
            f, t = map(int, tag.split(":"))
            self.direction_mask |= (self.fold == f) & (links[:, 2] == t)

    def pools(self):
        for f in range(5):
            for ids in combinations([k for k in range(5) if k != f], 3):
                yield f, ids, key(ids)

    @torch.no_grad()
    def waveform_contributions(self, X):
        """Return the six waveform contributions in ROUTES order."""
        if X.shape != (len(self.fold), 32, 360):
            raise ValueError("Expected N by 32 by 360 samples in microvolts at 256 Hz.")
        out = np.zeros((len(X), len(ROUTES)))
        for tag, head in self.w["direction"].items():
            f, t = map(int, tag.split(":"))
            mask = (self.fold == f) & (self.vs == t)
            if not mask.any():
                continue
            u = torch.as_tensor(X[mask][:, self.lanes, :], device=DEVICE, dtype=torch.float64)
            z = alpha_quadrants(u, 256)[0].cpu().numpy()
            out[mask, 0] = ((z - head["mean"]) / head["source_scale"]) @ head["coefficients"]

        wave = torch.as_tensor(X, dtype=torch.float64, device=DEVICE)
        voltage = wave[:, :, 257:333].mean(2) - wave[:, :, 180:257].mean(2)
        halves = wave.reshape(len(X), 32, 2, 180)
        hann = torch.hann_window(180, periodic=False, device=wave.device, dtype=wave.dtype)
        freq = np.fft.rfftfreq(180, 1 / 256)
        masks = [(freq >= lo) & (freq <= hi) for lo, hi in ((4.0, 8.0), (8.5, 12.0))]
        power = probe_log_powers(halves, hann, masks)
        self.power = power.cpu().numpy()
        theta, alpha = power.mean(1).unbind(2)
        early, late = power.mean((1, 3)).unbind(1)
        change = power[:, :, 0] - power[:, :, 1]
        adv = -change[:, :, 1]
        features = [
            voltage - voltage.mean(1, keepdim=True),
            power.mean((1, 3)),
            torch.stack((alpha[:, 0] - alpha[:, 1], early - late, alpha[:, 0] - theta[:, 0]), 1),
            torch.cat((-adv.mean(1, keepdim=True), adv), 1),
            (change - change.mean(1, keepdim=True)).transpose(1, 2).flatten(1),
        ]
        for f, ids, tag in self.pools():
            ix = np.flatnonzero((self.fold == f) & self.vs)
            if not len(ix):
                continue
            for j, (label, x) in enumerate(zip(ROUTES[1:], features), 1):
                fit = self.w[label]
                pool = fit["pools"][tag]
                signals = []
                for pair in pool["routes"]:
                    r = fit["readouts"][key(pair)]
                    v = x.new_tensor(r["weight"])
                    y = (x[ix] * v).sum(1) if label == "voltage" else x[ix] @ v
                    signals.append(y + r["bias"])
                z = torch.stack(signals).mean(0)
                if label == "spatial_spectrum":
                    z = pool["a"] * z.clamp_min(0) + pool["b"] * z.clamp_max(0)
                else:
                    z = z * pool["beta" if label == "voltage" else "gamma"]
                out[ix, j] += z.cpu().numpy() / 4
        return out

    @torch.no_grad()
    def forward(self, X, base_logit, hidden, tree, channels, single, fusion):
        """Combine source-fold outputs in log odds and return positive-class probabilities.

        hidden[(a,b)] and tree[(a,b)] have shapes (2,N,80) and (2,N,2).
        channels[(a,b)] and single[a] contain N by 32 class probabilities.
        fusion["abc"] contains the original, unweighted and balanced logits.
        Keys identify source folds. All inputs share the same window order."""

        eta = np.asarray(base_logit, dtype=float).copy()
        if eta.shape != self.fold.shape:
            raise ValueError("One base logit per row is required.")
        eta += self.waveform_contributions(X).sum(1)

        def tensor(x):
            return torch.as_tensor(x, device=DEVICE, dtype=torch.float64)

        def odds(x):
            return tensor(x).logit(eps=torch.finfo(torch.float64).eps)

        for f, ids, tag in self.pools():
            ix = np.flatnonzero(self.fold == f)
            if not len(ix):
                continue
            task = torch.as_tensor(self.vs[ix], device=DEVICE)
            raw, natural, balanced = tensor(fusion[tag])[ix].unbind(1)
            mix = torch.where(task, balanced + self.w["prior"][tag], natural) - raw
            sart = torch.zeros_like(mix)
            vs = torch.zeros_like(mix)
            pairs = list(combinations(ids, 2))
            h = {p: tensor(hidden[p])[:, ix] for p in pairs}

            for b, conf in enumerate(self.w["convolution"]):
                proj = {}
                for p in pairs:
                    coef = conf["readouts"][key(p)]
                    proj[p] = (h[p][b] - tensor(coef["center"])) @ tensor(coef["axis"])
                x = route_mean(ids, proj)
                w = conf["pools"][tag]
                sart += w["slope"] * x / 2

            for name in ("context", "residual", "local"):
                fit = self.w[name]
                z = {}
                for p in pairs:
                    r = fit["readouts"][key(p)]
                    weight, bias = tensor(r["weight"]), tensor(r["bias"])
                    if name == "residual":
                        z[p] = (h[p] @ weight + bias[:, None, :]).mean(0)
                    else:
                        z[p] = ((h[p] * weight[:, None, :]).sum(2) + bias[:, None]).mean(0)
                y = route_mean(ids, z)
                w = fit["pools"][tag]
                if name == "residual":
                    a, b = w["projection"]
                    y = y[:, 1] - a - b * y[:, 0]
                vs += w["beta"] * y + w.get("shift", 0)

            branch = {}
            for p in pairs:
                u, v = tensor(tree[p])[:, ix].unbind(2)
                joint = -torch.logsumexp(torch.stack((-u, -v, -u - v)), 0)
                center = tensor(self.w["tree"]["center"][key(p)])
                branch[p] = (joint - center[:, None]).mean(0)
            vs += self.w["tree"]["pools"][tag]["beta"] * route_mean(ids, branch)

            for j, (a, b) in enumerate(self.w["channel_mean"]["pools"][tag]["routes"]):
                l = odds(channels[a, b])[ix]
                order = l.sort(1).values
                mean = self.w["channel_mean"]["pools"][tag]
                rank = self.w["channel_rank"]["pools"][tag]
                sart += mean["beta"] * (l.mean(1) - mean["centers"][j][0]) / 3
                med = order[:, 15:17].mean(1) - rank["centers"][j][1]
                trimmed = order[:, 8:24].mean(1) - rank["centers"][j][2]
                sart += rank["beta"] * (med - trimmed) / 3
            for j, (a, b) in enumerate(self.w["disagreement"]["pools"][tag]["routes"]):
                power = ((odds(single[a])[ix] - odds(single[b])[ix]) / 2).square()
                d = power.mean(1).sqrt()
                drop = d - ((power.sum(1) - power.amax(1)).clamp_min(0) / 31).sqrt()
                spread = self.w["disagreement"]["pools"][tag]
                trim = self.w["dispersion"]["pools"][tag]
                vs += spread["gamma"] * (d - spread["centers"][j][0]) / 3
                vs -= trim["gamma"] * (drop - trim["centers"][j][1]) / 3
            eta[ix] += (mix + torch.where(task, vs, sart)).cpu().numpy() / 4
        if not np.isfinite(eta).all():
            raise ValueError("Non-finite held-out prediction")
        return expit(eta)
