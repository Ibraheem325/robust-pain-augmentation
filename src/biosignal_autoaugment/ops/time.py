"""Time-domain operations: they move samples along the time axis.

All of them build ONE time mapping and apply it to every channel, so EDA, ECG
and EMG stay synchronised. Lengths are fractions of the window, so the
operations behave the same at 512 Hz, 256 Hz or 25 Hz.

Signature (same as the magnitude operations):
    op(x, value, rng) -> np.ndarray      x: (channels, time)

Adapted from uchidalab/time_series_augmentation (Iwana & Uchida, Apache-2.0),
with fixes: shared warps across channels, a monotonic time warp, and correct
edge cases.
"""

import numpy as np
from scipy.interpolate import CubicSpline


def _resample(x, positions):
    """Read every channel of x at (fractional) time positions."""
    steps = np.arange(x.shape[1])
    return np.stack([np.interp(positions, steps, channel) for channel in x])


def time_warp(x, sigma, rng, knots=4):
    """Smoothly speed up and slow down time.

    A random speed curve (cubic spline through `knots + 2` points drawn from
    N(1, sigma)) is integrated into a monotonic time mapping. Integrating
    the speed guarantees time never runs backwards, even for large sigma.
    """
    length = x.shape[1]
    if sigma <= 0:
        return x.copy()
    knot_pos = np.linspace(0, length - 1, knots + 2)
    speed = CubicSpline(knot_pos, rng.normal(1.0, sigma, knots + 2))(np.arange(length))
    speed = np.clip(speed, 0.1, None)
    mapping = np.cumsum(speed)
    mapping = (mapping - mapping[0]) / (mapping[-1] - mapping[0]) * (length - 1)
    return _resample(x, mapping)


def window_warp(x, window_ratio, rng, scales=(0.5, 2.0)):
    """Stretch (x2) or compress (x0.5) one random window, then refit the length.

    window_ratio is the window size as a fraction of the sample length,
    e.g. 0.1 = 10% of the window, as in the survey and the biobehavioral paper.
    """
    length = x.shape[1]
    size = int(np.ceil(window_ratio * length))
    if size < 2:
        return x.copy()
    start = rng.integers(0, length - size + 1)
    end = start + size
    scale = rng.choice(scales)
    positions = np.concatenate([
        np.arange(start),
        np.linspace(start, end - 1, max(2, int(round(size * scale)))),
        np.arange(end, length),
    ])
    fitted = np.interp(np.linspace(0, len(positions) - 1, length),
                       np.arange(len(positions)), positions)
    return _resample(x, fitted)


def window_slice(x, keep_ratio, rng):
    """Crop a random segment keeping `keep_ratio` of the length, then stretch it back.

    keep_ratio=0.9 keeps 90% of the window (the usual default).
    """
    length = x.shape[1]
    target = int(np.ceil(keep_ratio * length))
    if target >= length:
        return x.copy()
    start = rng.integers(0, length - target + 1)
    return _resample(x, np.linspace(start, start + target - 1, length))


def window_mask(x, mask_ratio, rng):
    """Time-series Cutout: replace a random window by a straight line.

    The masked part is linearly interpolated between its edges, which avoids
    the artificial jumps that filling with zeros or the mean would create.
    """
    length = x.shape[1]
    size = int(round(mask_ratio * length))
    if size < 1:
        return x.copy()
    start = rng.integers(1, length - size) if length - size > 1 else 0
    end = min(start + size, length - 1)
    out = x.copy()
    ramp = np.linspace(0.0, 1.0, end - start + 1)
    for c in range(x.shape[0]):
        out[c, start:end + 1] = x[c, start] + ramp * (x[c, end] - x[c, start])
    return out
