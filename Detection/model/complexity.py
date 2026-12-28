"""Single-window temporal complexity."""

import numpy as np


def phrases(b):
    n = len(b)
    i = 0
    c = 0
    while i < n:
        c += 1
        rem = n - i
        lo = 0
        hi = min(8, rem + 1)
        while hi <= rem and b.find(b[i : i + hi], 0, i + hi - 1) >= 0:
            lo = hi
            hi = min(hi * 2, rem + 1)
        while hi - lo > 1:
            k = (hi + lo) // 2
            if b.find(b[i : i + k], 0, i + k - 1) >= 0:
                lo = k
            else:
                hi = k
        i += hi
    return c


def code(binary):
    x = binary.reshape(-1, 360)
    return np.fromiter((phrases(row.tobytes()) for row in x), float, count=len(x)).reshape(
        binary.shape[:-1]
    ) * (np.log2(360) / 360)


def measure(x):
    """Binary phrase counts relative to eight phase-randomized surrogates."""
    x = x.astype(float) - x.astype(float).mean(-1, keepdims=True)
    z = np.fft.rfft(x)

    def binary(a):
        return a >= np.median(a, axis=-1, keepdims=True)

    ph = np.ones((8, 181), complex)
    ph[:, 1:-1] = np.exp(2j * np.pi * np.random.default_rng(36).random((8, 179)))
    return dict(lz=code(binary(x)), null=np.stack([code(binary(np.fft.irfft(z * q))) for q in ph]))
