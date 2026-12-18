"""PainMonit Experimental Dataset (PMED), converted to the format of BioVid.

Reads the preprocessed PainMonit files (one window per heat stimulus):
    X_pre.npy      (N, T, 6, 1) as provided, or (N, T, 6) or (N, 6, T); 10 s windows at 250 Hz
    y_heater.npy   (N, 6) one-hot heater level, or (N,) level 0-5
    subjects.npy   (N,) participant of each window
Raw channels: 0 = BVP, 1 = EDA (Empatica E4), 2 = respiration, 3 = EDA (RespiBAN),
4 = ECG, 5 = EMG.

build_painmonit() keeps EDA (RespiBAN), ECG and EMG, cuts a segment of each window,
resamples it to 256 Hz and writes one .npz with X (N, 3, T'), y (N,) and subject (N,),
the same format as partA_clean.npz. It can therefore be loaded with load_biovid(),
e.g. load_biovid(path, classes=(0, 5)) for no pain against the highest heater level.

The data itself is never stored in this repository.
"""

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

CHANNELS = {"eda": 3, "ecg": 4, "emg": 5}       # raw channel of each modality
N_RAW_CHANNELS = 6


def build_painmonit(data_dir, out_path, segment=(2.0, 10.0), fs_in=250, fs_out=256):
    """Convert the preprocessed PainMonit files to one .npz for load_biovid.

    data_dir: folder with X_pre.npy, y_heater.npy and subjects.npy
    segment:  (start, end) in seconds within each window
    fs_in:    sampling rate of X_pre.npy; fs_out: sampling rate of the output
              (256 Hz as for BioVid, so that kernel sizes and the corruptions
              have the same meaning in time)
    Returns the number of windows written.
    """
    import os

    X = np.load(os.path.join(data_dir, "X_pre.npy"), mmap_mode="r")
    while X.ndim > 3 and X.shape[-1] == 1:        # (N, T, 6, 1) -> (N, T, 6)
        X = X[..., 0]
    y = np.load(os.path.join(data_dir, "y_heater.npy"))
    groups = np.load(os.path.join(data_dir, "subjects.npy"))

    if X.ndim != 3 or N_RAW_CHANNELS not in X.shape[1:]:
        raise ValueError(f"X_pre.npy has shape {X.shape}, expected (N, 6, T) or (N, T, 6)")
    channel_axis = 1 if X.shape[1] == N_RAW_CHANNELS else 2
    if y.ndim == 2:
        if not np.allclose(y.sum(axis=1), 1):
            raise ValueError("y_heater.npy is 2-D but not one-hot")
        y = y.argmax(axis=1)
    if not (len(X) == len(y) == len(groups)):
        raise ValueError(f"lengths differ: X {len(X)}, y {len(y)}, subjects {len(groups)}")

    t = X.shape[2] if channel_axis == 1 else X.shape[1]
    start, end = int(round(segment[0] * fs_in)), int(round(segment[1] * fs_in))
    if not 0 <= start < end <= t:
        raise ValueError(f"segment {segment} s does not fit a window of {t / fs_in:.2f} s at {fs_in} Hz")

    idx = list(CHANNELS.values())
    raw = X[:, idx, start:end] if channel_axis == 1 else np.moveaxis(X[:, start:end, idx], 2, 1)
    raw = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("X_pre.npy contains NaN or infinite values in the selected channels")

    ratio = Fraction(fs_out, fs_in)
    out = resample_poly(raw, ratio.numerator, ratio.denominator, axis=2)
    np.savez(out_path, X=out.astype(np.float32), y=y.astype(np.int64), subject=groups)
    return len(y)
