"""Test-time corruptions for robustness evaluation (never used for training).

Following Hendrycks & Dietterich (2019), a trained model is tested on copies of
the test data with several corruption types at several severities. Severity is
the signal-to-noise ratio (SNR) in dB:

    SNR = 10 log10(P_signal / P_noise)     20 dB = weak ... 0 dB = noise as strong as the signal

P_signal is computed per subject and channel, as the mean within-window
variance over all of the subject's test windows. The noise level therefore
does not depend on the class of a window (pain windows with larger responses
do not get more noise than baseline windows).

Corruption types (realistic artefacts of physiological recordings):
  baseline_wander  slow additive drift, 2-3 sinusoids of 0.05-0.5 Hz
  powerline        50 Hz mains interference with random phase
  motion           motion artefacts: 1-3 sudden transients per window
                   (fast rise, exponential decay of 0.05-0.5 s), random sign
  gaussian         white Gaussian noise (the same kind of noise as the
                   training augmentation "jitter", i.e. a "seen" corruption)

The corrupted data are deterministic for a given seed, so all models are
tested on exactly the same noisy windows (paired comparison).
"""

import numpy as np

CORRUPTIONS = ("baseline_wander", "powerline", "motion", "gaussian")
SNRS = (20, 15, 10, 5, 0)                       # dB, weak -> strong


def _baseline_wander(rng, n, fs):
    t = np.arange(n) / fs
    k = rng.integers(2, 4)
    freqs = rng.uniform(0.05, 0.5, k)
    amps = rng.uniform(0.5, 1.0, k)
    phases = rng.uniform(0, 2 * np.pi, k)
    return (amps[:, None] * np.sin(2 * np.pi * freqs[:, None] * t + phases[:, None])).sum(0)


def _powerline(rng, n, fs, freq=50.0):
    t = np.arange(n) / fs
    return np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))


def _motion(rng, n, fs):
    t = np.arange(n) / fs
    out = np.zeros(n)
    for _ in range(rng.integers(1, 4)):
        onset = rng.uniform(0, t[-1])
        tau = rng.uniform(0.05, 0.5)
        rise = 0.02                                             # 20 ms rise
        dt = t - onset
        shape = np.where(dt < 0, 0.0, np.where(dt < rise, dt / rise, np.exp(-(dt - rise) / tau)))
        out += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0) * shape
    return out


def _gaussian(rng, n, fs):
    return rng.standard_normal(n)


_NOISE = {"baseline_wander": _baseline_wander, "powerline": _powerline,
          "motion": _motion, "gaussian": _gaussian}


def make_noise(name, rng, n, fs=256):
    """One noise trace of length n with zero mean and unit variance."""
    if name not in _NOISE:
        raise KeyError(f"Unknown corruption '{name}'. Available: {list(_NOISE)}")
    noise = _NOISE[name](rng, n, fs)
    noise = noise - noise.mean()
    std = noise.std()
    return noise / std if std > 0 else noise


def signal_power(X):
    """Mean within-window variance per channel: X (N, C, T) -> (C,)."""
    return X.var(axis=2).mean(axis=0)


def corrupt(X, name, snr_db, channels=None, seed=0, fs=256):
    """Return a corrupted copy of X (N, C, T); the input is not modified.

    channels: channel indices to corrupt (None = all), e.g. [0] for EDA only.
    seed:     int or sequence of ints; the same seed gives the same noise.
    """
    X = np.asarray(X)
    out = np.array(X, dtype=np.float32, copy=True)
    channels = range(X.shape[1]) if channels is None else channels
    rng = np.random.default_rng(seed)
    power = signal_power(X.astype(np.float64))
    for c in channels:
        scale = np.sqrt(power[c] / 10 ** (snr_db / 10))
        for i in range(len(X)):
            out[i, c] += scale * make_noise(name, rng, X.shape[2], fs)
    return out
