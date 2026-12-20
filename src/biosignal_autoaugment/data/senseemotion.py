"""SenseEmotion dataset, converted to the format of BioVid.

The provided archive (sense_emotion.tar.gz) has the same layout as BioVid Part A:
    SenseEmotion/{Test,Train}/{ECG,EMG,GSR,RSP}/<subject>_data.npy   (windows, 1664)
    SenseEmotion/{Test,Train}/{ECG,EMG,GSR,RSP}/<subject>_label.npy  (windows, 1), classes 0-3
Class 0 is the baseline and 1-3 the three heat levels. The 'Test' folder holds every
window once; 'Train' presumably holds shifted versions, as for BioVid.

build_senseemotion() keeps GSR (= EDA), ECG and EMG of one folder and writes one .npz
with X (N, 3, T), y (N,) and subject (N,), the same format as partA_clean.npz. It can
therefore be loaded with load_biovid(), e.g. load_biovid(path, classes=(0, 3)) for the
baseline against the highest heat level. The archive is read as a stream, nothing is
unpacked to disk.

The data itself is never stored in this repository.
"""

import io
import os
import tarfile

import numpy as np

SIGNALS = ("GSR", "ECG", "EMG")          # channel order in X: EDA, ECG, EMG


def _match(path, split, signals):
    """(signal, subject, kind) if path is <split>/<signal>/<subject>_{data,label}.npy, else None."""
    parts = path.replace("\\", "/").split("/")
    if len(parts) < 3 or parts[-3] != split or parts[-2] not in signals:
        return None
    name = parts[-1]
    if name.startswith("._"):            # macOS resource files
        return None
    for kind in ("data", "label"):
        if name.endswith(f"_{kind}.npy"):
            return parts[-2], name[:-len(f"_{kind}.npy")], kind
    return None


def _read_files(source, split, signals):
    """{(signal, subject, kind): array} from a .tar(.gz) archive or an extracted folder."""
    files = {}
    if os.path.isdir(source):
        for root, _, names in os.walk(source):
            for name in names:
                key = _match(os.path.join(root, name), split, signals)
                if key is not None:
                    if key in files:
                        raise ValueError(f"{key[1]}: {key[0]} {key[2]} found twice")
                    files[key] = np.load(os.path.join(root, name))
    else:
        with tarfile.open(source, "r|*") as tar:      # stream: one pass over the archive
            for member in tar:
                key = _match(member.name, split, signals) if member.isfile() else None
                if key is not None:
                    if key in files:
                        raise ValueError(f"{key[1]}: {key[0]} {key[2]} found twice")
                    files[key] = np.load(io.BytesIO(tar.extractfile(member).read()))
    return files


def build_senseemotion(source, out_path, split="Test", signals=SIGNALS):
    """Convert one folder of the SenseEmotion archive to one .npz for load_biovid.

    source:  sense_emotion.tar.gz as provided, or the folder it was extracted to
    split:   'Test' (every window once) or 'Train'
    signals: folders to keep, in channel order (default GSR = EDA, ECG, EMG)
    Writes out_path (.npz) with X (N, len(signals), T) float32, y (N,) int64 and
    subject (N,), subjects in alphabetical order, and returns its number of windows.
    Raises ValueError if a subject lacks a signal or a label file, or if the signals
    of a subject differ in labels or number of windows.
    """
    files = _read_files(source, split, signals)
    subjects = sorted({s for _, s, _ in files})
    if not subjects:
        raise ValueError(f"no {split}/<signal>/<subject>_data.npy files in {source}")
    X, y, groups = [], [], []
    for s in subjects:
        data, labels = [], None
        for sig in signals:
            if (sig, s, "data") not in files or (sig, s, "label") not in files:
                raise ValueError(f"{s}: {sig} data or labels missing")
            d, lab = files[(sig, s, "data")], files[(sig, s, "label")].ravel()
            if d.ndim != 2 or len(d) != len(lab):
                raise ValueError(f"{s}: {sig} has data of shape {d.shape} for {len(lab)} labels")
            if labels is None:
                labels = lab
            elif not np.array_equal(labels, lab):
                raise ValueError(f"{s}: labels differ between signals")
            data.append(d.astype(np.float32))
        if len({d.shape[1] for d in data}) != 1:
            raise ValueError(f"{s}: window lengths differ between signals")
        X.append(np.stack(data, axis=1))
        y.append(labels)
        groups.append(np.full(len(labels), s))
    if len({x.shape[2] for x in X}) != 1:
        raise ValueError("window lengths differ between subjects")
    X, y, groups = np.concatenate(X), np.concatenate(y).astype(np.int64), np.concatenate(groups)
    if not np.isfinite(X).all():
        raise ValueError("data contains NaN or infinite values")
    np.savez(out_path, X=X, y=y, subject=groups)
    return len(y)
