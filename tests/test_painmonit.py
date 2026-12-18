"""PainMonit conversion tests on small fake files with the layout of the preprocessed data."""

import numpy as np
import pytest

from biosignal_autoaugment.data import build_painmonit, load_biovid


def _write(tmp_path, channels_last=False, one_hot=True, n=24, fs=250, seconds=10, trailing_axis=False):
    t = np.arange(fs * seconds) / fs
    X = np.zeros((n, 6, len(t)), dtype=np.float32)
    for c in range(6):
        X[:, c] = c + np.sin(2 * np.pi * 1.0 * t)          # channel c has offset c
    level = np.tile(np.arange(6), n // 6)
    y = np.eye(6, dtype=np.float32)[level] if one_hot else level
    subjects = np.repeat(np.arange(n // 6), 6)
    X = np.moveaxis(X, 1, 2) if channels_last else X
    np.save(tmp_path / "X_pre.npy", X[..., None] if trailing_axis else X)
    np.save(tmp_path / "y_heater.npy", y)
    np.save(tmp_path / "subjects.npy", subjects)
    return level, subjects


@pytest.mark.parametrize("channels_last, trailing_axis", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("one_hot", [True, False])
def test_build_painmonit(tmp_path, channels_last, trailing_axis, one_hot):
    """(True, True) is the layout of the provided file: (N, 2500, 6, 1), 10 s at 250 Hz."""
    level, subjects = _write(tmp_path, channels_last, one_hot, trailing_axis=trailing_axis)
    out = tmp_path / "painmonit.npz"
    assert build_painmonit(tmp_path, out) == 24
    d = np.load(out)
    assert d["X"].shape == (24, 3, 8 * 256)                 # 2-10 s at 256 Hz
    assert d["X"].dtype == np.float32
    np.testing.assert_array_equal(d["y"], level)
    np.testing.assert_array_equal(d["subject"], subjects)
    # EDA (RespiBAN), ECG, EMG = raw channels 3, 4, 5; the offsets survive resampling
    np.testing.assert_allclose(d["X"][0].mean(axis=1), [3, 4, 5], atol=0.05)


def test_load_as_binary_task(tmp_path):
    _write(tmp_path)
    out = tmp_path / "painmonit.npz"
    build_painmonit(tmp_path, out)
    X, y, groups = load_biovid(out, classes=(0, 5))
    assert X.shape == (8, 3, 2048) and set(y.tolist()) == {0, 1}
    assert len(np.unique(groups)) == 4


def test_segment_must_fit(tmp_path):
    _write(tmp_path)
    with pytest.raises(ValueError, match="does not fit"):
        build_painmonit(tmp_path, tmp_path / "x.npz", segment=(2.0, 12.0))


def test_wrong_channel_count(tmp_path):
    np.save(tmp_path / "X_pre.npy", np.zeros((6, 5, 100), dtype=np.float32))
    np.save(tmp_path / "y_heater.npy", np.zeros(6))
    np.save(tmp_path / "subjects.npy", np.zeros(6))
    with pytest.raises(ValueError, match="expected"):
        build_painmonit(tmp_path, tmp_path / "x.npz")
