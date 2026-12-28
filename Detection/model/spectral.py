import numpy as np

BANDS = {
    "theta1": (4.0, 6.0),
    "theta2": (6.5, 8.0),
    "alpha1": (8.5, 10.0),
    "alpha2": (10.5, 13.0),
    "beta1": (13.5, 18.0),
    "beta2": (18.5, 30.0),
    "gamma1": (30.5, 40.0),
    "gamma2": (40.0, 49.5),
}

RATE = 256


def spectral_power(signal):
    from mne.time_frequency import psd_array_multitaper

    pieces = []
    for start in range(0, len(signal), 64):
        epochs = np.asarray(signal[start : start + 64], dtype=np.float64).transpose(0, 2, 1)
        power, freq = psd_array_multitaper(epochs, RATE, fmin=4, fmax=50, output="power", verbose=False)
        bands = np.stack(
            [power[:, :, (freq >= lo) & (freq <= hi)].mean(axis=-1) for lo, hi in BANDS.values()], axis=-1
        )
        pieces.append(bands.reshape(len(epochs), -1))
    if not pieces:
        return np.empty((0, signal.shape[-1] * len(BANDS)))
    return np.concatenate(pieces)
