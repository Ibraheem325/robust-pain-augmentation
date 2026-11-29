"""BioVid Heat Pain Database, Part A (biosignals).

Reads one file with the unshifted windows of all 87 subjects, built from the
Test folder of BioVid Part A with build_partA():
    partA_clean.npz  with  X: (8700, 3, 1152)  y: (8700,)  subject: (8700,)
Channels are GSR (= EDA), ECG, EMG (trapezius). Labels: 0 = BL1 (no pain),
1-4 = PA1-PA4. Windows are 1152 samples, 4.5 s at 256 Hz.

The data itself is never stored in this repository (BioVid licence).
"""

import os
import warnings

import numpy as np

FS = 256                                  # Hz (assumed, see above)
MODALITIES = ["eda", "ecg", "emg"]        # channel order in X
CLASS_NAMES = {0: "BL1", 1: "PA1", 2: "PA2", 3: "PA3", 4: "PA4"}


def load_biovid(path, classes=(0, 4), normalize="subject", clip=20.0):
    """Load BioVid Part A and prepare it for training.

    path:      path to partA_clean.npz
    classes:   original labels to keep, in order. They are renumbered
               0, 1, ...: e.g. (0, 4) -> BL1 = 0, PA4 = 1.
    normalize: "subject" = robust scaling per subject and channel
               (median 0, IQR 1), which removes each person's baseline;
               None = keep the values as stored.
    clip:      after normalisation, limit values to [-clip, clip] to remove
               rare artifacts. With 20, only ~0.014% of EMG values change
               (checked on BioVid Part A); EDA and ECG stay untouched.
               None = no clipping.

    Returns X (N, 3, T) float32, y (N,) int64, groups (N,) subject IDs.
    """
    data = np.load(path)
    X, y, groups = data["X"], data["y"], data["subject"]

    keep = np.isin(y, classes)
    X, y, groups = X[keep], y[keep], groups[keep]
    new_label = {c: i for i, c in enumerate(classes)}      # e.g. {0: 0, 4: 1}
    y = np.array([new_label[v] for v in y])

    if normalize == "subject":
        X = normalize_per_subject(X, groups)
    elif normalize is not None:
        raise ValueError(f"normalize must be 'subject' or None, got {normalize!r}")

    if clip is not None:
        X = np.clip(X, -clip, clip)

    return X.astype(np.float32), y.astype(np.int64), groups


def subject_stats(X, groups):
    """Median and IQR per subject and channel: {subject: (median (C,), iqr (C,))}."""
    stats = {}
    for s in np.unique(groups):
        values = X[groups == s].astype(np.float64)
        q25, median, q75 = np.percentile(values, [25, 50, 75], axis=(0, 2))
        iqr = np.where(q75 > q25, q75 - q25, 1.0)
        stats[s] = (median, iqr)
    return stats


def normalize_per_subject(X, groups, stats=None):
    """Robust scaling per subject and channel: (x - median) / IQR.

    Uses all of a subject's samples (no labels), as in Farmani et al. (2025).
    In LOSO this includes the unlabeled test subject, a common practice on
    BioVid; report it as part of the protocol.
    stats: optional {subject: (median, iqr)} from subject_stats(); by default
           computed from X itself. X may have extra axes before (channels, time).
    """
    stats = stats or subject_stats(X, groups)
    X = X.astype(np.float64).copy()
    for s, (median, iqr) in stats.items():
        idx = groups == s
        X[idx] = (X[idx] - median[:, None]) / iqr[:, None]
    return X


SHIFTS_S = tuple(0.25 * k for k in range(-4, 5))      # -1 ... +1 s in steps of 250 ms


def build_partA(test_dir, out_path):
    """Collect the unshifted windows of BioVid Part A into one file for load_biovid.

    test_dir: the 'Test' folder of BioVid Part A as provided, with the subfolders
              GSR, ECG and EMG and, per subject, <subject>_data.npz (windows,
              time, 1) and <subject>_label.npz (labels 0-4).
    Writes out_path (.npz) with X (N, 3, T) in the channel order EDA (= GSR), ECG,
    EMG, y (N,) and subject (N,), subjects in alphabetical order, and returns its
    number of windows.
    """
    signals = ("GSR", "ECG", "EMG")
    subjects = sorted(f[:-len("_data.npz")] for f in os.listdir(os.path.join(test_dir, signals[0]))
                      if f.endswith("_data.npz"))
    if not subjects:
        raise ValueError(f"no <subject>_data.npz files in {os.path.join(test_dir, signals[0])}")
    X, y, groups = [], [], []
    for s in subjects:
        data, labels = [], None
        for sig in signals:
            data.append(np.load(os.path.join(test_dir, sig, f"{s}_data.npz"))["data"][..., 0])
            lab = np.load(os.path.join(test_dir, sig, f"{s}_label.npz"))["data"].ravel()
            if labels is None:
                labels = lab
            elif not np.array_equal(labels, lab):
                raise ValueError(f"{s}: labels differ between signals")
        X.append(np.stack(data, axis=1))
        y.append(labels)
        groups.append(np.full(len(labels), s))
    X, y, groups = np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.int64), np.concatenate(groups)
    np.savez(out_path, X=X, y=y, subject=groups)
    return len(y)


def load_biovid_shifted(path, train_dir, classes=(0, 4), normalize="subject", clip=20.0, cache=None):
    """BioVid Part A with the window shifting of Thiam et al. (2019).

    Thiam et al. shift the 4.5 s window backward and forward in time in steps of
    250 ms, up to 1 s in each direction, and train on all nine versions (testing
    on the unshifted window only). The shifted windows are read from the BioVid
    'Train' folder (train_dir/{GSR,ECG,EMG}/<subject>_data.npz, 900 windows per
    subject: nine blocks of 100, block k shifted by SHIFTS_S[k]; block 4 is the
    unshifted window, identical to the 'Test' folder).
    Caution: in the BioVid Train folder, the nine versions of the baseline windows
    (class 0) are identical copies of the unshifted window; only the pain windows
    are shifted, so this is not the published method for class 0. A warning is
    issued. (Training on all nine versions with the two-class schedule gave chance
    accuracy, but so did training on nine identical copies of every window: the
    nine-fold longer training overfits by itself, so window shifting is trained
    for 6 instead of 50 epochs, see notebooks/run_experiments.ipynb.)

    Returns X, y, groups exactly as load_biovid(path, classes, normalize, clip),
    plus X_shift (N, 9, 3, T): the nine shifted versions of every window of X,
    normalised with the same per-subject statistics as X (computed from the
    unshifted windows). Every window of X is matched to its unshifted version in
    the Train folder by content, so the order of the files does not matter.
    cache: optional .npz path to store/load the matched raw shifted windows.
    """
    data = np.load(path)
    X_raw, y_all, g_all = data["X"], data["y"], data["subject"]
    keep = np.isin(y_all, classes)
    X_raw, y_raw, groups = X_raw[keep], y_all[keep], g_all[keep]

    if cache is not None and os.path.exists(cache):
        c = np.load(cache)
        if not (np.array_equal(c["subject"], groups) and np.array_equal(c["y"], y_raw)):
            raise ValueError(f"{cache} does not match {path} with classes {classes}")
        X_shift_raw = c["X_shift"]
    else:
        X_shift_raw = np.empty((len(y_raw), len(SHIFTS_S)) + X_raw.shape[1:], dtype=np.float32)
        for s in np.unique(groups):
            idx = np.flatnonzero(groups == s)
            blocks, labels = [], None
            for sig in ("GSR", "ECG", "EMG"):
                d = np.load(os.path.join(train_dir, sig, f"{s}_data.npz"))["data"][..., 0]
                lab = np.load(os.path.join(train_dir, sig, f"{s}_label.npz"))["data"].ravel()
                if labels is None:
                    labels = lab
                elif not np.array_equal(labels, lab):
                    raise ValueError(f"{s}: labels differ between signals")
                blocks.append(d)
            tr = np.stack(blocks, axis=1)                                  # (900, 3, T)
            n = len(tr) // len(SHIFTS_S)
            tr = tr.reshape(len(SHIFTS_S), n, *tr.shape[1:])               # (9, 100, 3, T)
            labels = labels.reshape(len(SHIFTS_S), n)
            if not (labels == labels[4]).all():
                raise ValueError(f"{s}: labels differ between shifts")
            centre = tr[4]
            for i in idx:                                                  # match by content
                diff = np.abs(centre - X_raw[i]).max(axis=(1, 2))
                j = int(diff.argmin())
                scale = np.abs(X_raw[i]).max() + 1e-12
                if diff[j] > 1e-4 * scale or labels[4, j] != y_raw[i]:
                    raise ValueError(f"{s}: window {i} not found in {train_dir} (max diff {diff[j]:.3g})")
                X_shift_raw[i] = tr[:, j]
            for c in np.unique(labels[4]):                                 # are the versions really shifted?
                same = all(np.array_equal(tr[k][labels[4] == c], centre[labels[4] == c])
                           for k in range(len(SHIFTS_S)) if k != 4)
                if same:
                    warnings.warn(f"{s}: the {len(SHIFTS_S)} versions of class {c} are identical copies, "
                                  "not shifted windows (found in the BioVid Train folder for class 0)")
        if cache is not None:                    # write to a temporary file, then rename (safe if
            tmp = f"{cache}.{os.getpid()}.tmp.npz"   # several notebooks build the cache at once)
            np.savez(tmp, X_shift=X_shift_raw, y=y_raw, subject=groups)
            os.replace(tmp, cache)

    new_label = {c: i for i, c in enumerate(classes)}
    y = np.array([new_label[v] for v in y_raw])
    X, X_shift = X_raw, X_shift_raw
    if normalize == "subject":
        stats = subject_stats(X_raw, groups)
        X = normalize_per_subject(X_raw, groups, stats)
        X_shift = normalize_per_subject(X_shift_raw, groups, stats)
    elif normalize is not None:
        raise ValueError(f"normalize must be 'subject' or None, got {normalize!r}")
    if clip is not None:
        X, X_shift = np.clip(X, -clip, clip), np.clip(X_shift, -clip, clip)
    return X.astype(np.float32), y.astype(np.int64), groups, X_shift.astype(np.float32)


def loso_folds(groups):
    """Leave-one-subject-out: yields (subject, train_idx, test_idx) per subject."""
    for s in np.unique(groups):
        test = np.flatnonzero(groups == s)
        train = np.flatnonzero(groups != s)
        yield s, train, test
