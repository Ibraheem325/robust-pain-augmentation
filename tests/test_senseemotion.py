"""SenseEmotion conversion tests on small fake files with the layout of the provided archive."""

import os
import tarfile

import numpy as np
import pytest

from biosignal_autoaugment.data import build_senseemotion, load_biovid

SUBJECTS = {"20160329_14_w": 8, "20160401_09_m": 12}      # subject -> windows
OFFSET = {"ECG": 1.0, "EMG": 2.0, "GSR": 3.0, "RSP": 4.0}  # signal -> value of its data
T = 1664


def _write(root, split="Test", mismatch=False, drop=None):
    """Write the fake folder root/SenseEmotion/<split>/<signal>/...; returns the labels per subject."""
    labels = {}
    for s, n in SUBJECTS.items():
        labels[s] = (np.arange(n) % 4).astype(np.uint8)[:, None]
        for sig, off in OFFSET.items():
            d = root / "SenseEmotion" / split / sig
            d.mkdir(parents=True, exist_ok=True)
            if (sig, s) == drop:
                continue
            np.save(d / f"{s}_data.npy", np.full((n, T), off) + np.arange(n)[:, None] / 100)
            lab = labels[s].copy()
            if mismatch and sig == "EMG":
                lab[0] = 3 - lab[0]
            np.save(d / f"{s}_label.npy", lab)
    return labels


def _tar(tmp_path):
    archive = tmp_path / "sense_emotion.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "SenseEmotion", arcname="SenseEmotion")
    return archive


@pytest.mark.parametrize("from_archive", [True, False])
def test_build_senseemotion(tmp_path, from_archive):
    labels = _write(tmp_path)
    _write(tmp_path, split="Train")
    source = _tar(tmp_path) if from_archive else tmp_path
    out = tmp_path / "se.npz"
    assert build_senseemotion(source, out) == 20                 # Test only, not Train
    d = np.load(out)
    assert d["X"].shape == (20, 3, T)
    assert d["X"].dtype == np.float32 and d["y"].dtype == np.int64
    names = sorted(SUBJECTS)
    np.testing.assert_array_equal(d["subject"], np.repeat(names, [SUBJECTS[s] for s in names]))
    np.testing.assert_array_equal(d["y"], np.concatenate([labels[s].ravel() for s in names]))
    # channel order GSR (EDA), ECG, EMG; window k keeps its position
    np.testing.assert_allclose(d["X"][0, :, 0], [3, 1, 2])
    np.testing.assert_allclose(d["X"][5, :, 0], [3.05, 1.05, 2.05], rtol=1e-6)


def test_load_as_binary_task(tmp_path):
    _write(tmp_path)
    out = tmp_path / "se.npz"
    build_senseemotion(_tar(tmp_path), out)
    X, y, g = load_biovid(out, classes=(0, 3), normalize=None)
    assert X.shape == (10, 3, T)                                  # windows of classes 0 and 3 only
    assert sorted(np.bincount(y).tolist()) == [5, 5]


def test_label_mismatch(tmp_path):
    _write(tmp_path, mismatch=True)
    with pytest.raises(ValueError, match="labels differ"):
        build_senseemotion(tmp_path, tmp_path / "se.npz")


def test_missing_signal(tmp_path):
    _write(tmp_path, drop=("ECG", "20160401_09_m"))
    with pytest.raises(ValueError, match="ECG data or labels missing"):
        build_senseemotion(_tar(tmp_path), tmp_path / "se.npz")


def test_ignores_macos_files_and_empty_source(tmp_path):
    with pytest.raises(ValueError, match="no Test"):
        build_senseemotion(tmp_path, tmp_path / "se.npz")
    _write(tmp_path)
    (tmp_path / "SenseEmotion" / "Test" / "GSR" / "._20160329_14_w_data.npy").write_bytes(b"\0\1")
    assert build_senseemotion(tmp_path, tmp_path / "se.npz") == 20
