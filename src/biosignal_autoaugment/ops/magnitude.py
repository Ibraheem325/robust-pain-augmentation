"""Magnitude-domain operations: they change signal values, never the timing.

Every operation has the same signature:
    op(x, value, rng) -> np.ndarray
where x has shape (channels, time), `value` is the operation's physical
parameter (already mapped from the shared 0-1 magnitude by the Augmenter),
and `rng` is a numpy Generator. The input is never modified.

Adapted from uchidalab/time_series_augmentation (Iwana & Uchida, Apache-2.0).
"""

import numpy as np
from scipy.interpolate import CubicSpline


def identity(x, value, rng):
    """Return an unchanged copy (needed by RandAugment / TrivialAugment)."""
    return x.copy()


def jitter(x, sigma, rng):
    """Add Gaussian noise; sigma is relative to each channel's std.

    Relative noise makes the operation independent of units (uS, mV, ...).
    Example: sigma=0.05 adds noise with 5% of the channel's standard deviation.
    """
    std = x.std(axis=1, keepdims=True)
    return x + rng.normal(0.0, 1.0, size=x.shape) * sigma * std


def scaling(x, sigma, rng):
    """Multiply each channel by its own random factor drawn from N(1, sigma)."""
    factors = rng.normal(1.0, sigma, size=(x.shape[0], 1))
    factors = np.clip(factors, 0.05, None)  # never flip the sign or zero out
    return x * factors


def flip(x, value, rng):
    """Invert the sign of the signal (e.g. reversed ECG leads). No magnitude."""
    return -x


def magnitude_warp(x, sigma, rng, knots=4):
    """Multiply each channel by a smooth random curve around 1.

    The curve is a cubic spline through `knots + 2` points drawn from N(1, sigma).
    Channels get independent curves: amplitude changes need no synchronisation.
    """
    channels, length = x.shape
    if sigma <= 0:
        return x.copy()
    knot_pos = np.linspace(0, length - 1, knots + 2)
    steps = np.arange(length)
    out = np.empty_like(x)
    for c in range(channels):
        curve = CubicSpline(knot_pos, rng.normal(1.0, sigma, knots + 2))(steps)
        out[c] = x[c] * curve
    return out
