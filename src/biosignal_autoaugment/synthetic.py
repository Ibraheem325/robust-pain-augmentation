"""Synthetic EDA, ECG and EMG windows for testing and visual checks.

These are NOT physiological data: they only mimic the rough shape of each
signal (a skin-conductance response, heartbeats, muscle bursts) so the
augmentations can be tested and plotted before real data is available.
"""

import numpy as np


def make_sample(fs=256, duration=5.5, pain=True, seed=None):
    """Return (x, modalities) with x of shape (3, fs*duration): EDA, ECG, EMG.

    pain=True adds a stronger skin-conductance response and a muscle burst.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * duration)) / fs

    # EDA: slow tonic level + one response (fast rise ~1 s, slow decay)
    amp = 0.8 if pain else 0.1
    onset = 1.5
    rise = np.clip((t - onset) / 1.0, 0, 1)
    decay = np.exp(-np.clip(t - onset - 1.0, 0, None) / 3.0)
    eda = 2.0 + 0.05 * t + amp * rise * decay + rng.normal(0, 0.005, t.size)

    # ECG: Gaussian-shaped P, QRS and T waves at ~70 bpm (faster under pain)
    hr = 85 if pain else 70
    ecg = np.zeros_like(t)
    for beat in np.arange(0.3, duration, 60 / hr):
        for offset, width, height in [(-0.2, 0.025, 0.1),   # P
                                      (0.0, 0.01, 1.0),     # R
                                      (0.25, 0.04, 0.3)]:   # T
            ecg += height * np.exp(-((t - beat - offset) ** 2) / (2 * width ** 2))
    ecg += rng.normal(0, 0.02, t.size)

    # EMG: zero-mean noise, with a burst of activity under pain
    envelope = 0.05 + (0.5 * np.exp(-((t - 2.5) ** 2) / 0.3) if pain else 0)
    emg = rng.normal(0, 1, t.size) * envelope

    return np.stack([eda, ecg, emg]), ["eda", "ecg", "emg"]
