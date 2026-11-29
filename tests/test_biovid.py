"""Loader tests on a small fake file with the same layout as partA_clean.npz."""

import numpy as np
import pytest

from biosignal_autoaugment.data import load_biovid, loso_folds


@pytest.fixture
def fake_file(tmp_path):
    rng = np.random.default_rng(0)
    subjects = np.repeat(["s1", "s2", "s3"], 10)          # 3 subjects x 10 samples
    y = np.tile(np.arange(5), 6)                           # classes 0-4
    X = rng.normal(5.0, 2.0, size=(30, 3, 64))             # offset: not normalised
    X[subjects == "s2"] += 10.0                            # a subject with a higher baseline
    path = tmp_path / "fake.npz"
    np.savez(path, X=X, y=y, subject=subjects)
    return path


def test_class_selection_and_relabel(fake_file):
    X, y, groups = load_biovid(fake_file, classes=(0, 4))
    assert X.shape == (12, 3, 64)                          # 2 of 5 classes kept
    assert set(y.tolist()) == {0, 1}                       # 0 -> 0, 4 -> 1
    assert X.dtype == np.float32 and y.dtype == np.int64


def test_per_subject_normalisation(fake_file):
    X, _, groups = load_biovid(fake_file, classes=(0, 1, 2, 3, 4))
    for s in np.unique(groups):
        for c in range(3):
            values = X[groups == s, c, :]
            q25, median, q75 = np.percentile(values, [25, 50, 75])
            assert median == pytest.approx(0.0, abs=1e-5)
            assert q75 - q25 == pytest.approx(1.0, abs=1e-5)


def test_no_normalisation_keeps_values(fake_file):
    raw = np.load(fake_file)["X"]
    X, _, _ = load_biovid(fake_file, classes=(0, 1, 2, 3, 4), normalize=None, clip=None)
    np.testing.assert_allclose(X, raw.astype(np.float32))


def test_loso_folds(fake_file):
    _, _, groups = load_biovid(fake_file, classes=(0, 1, 2, 3, 4))
    folds = list(loso_folds(groups))
    assert len(folds) == 3
    for subject, train, test in folds:
        assert set(groups[test]) == {subject}
        assert subject not in set(groups[train])
        assert len(train) + len(test) == len(groups)


def test_clipping_limits_extremes(fake_file):
    X, _, _ = load_biovid(fake_file, classes=(0, 1, 2, 3, 4), normalize=None, clip=6.0)
    assert X.max() <= 6.0 and X.min() >= -6.0
    raw = np.load(fake_file)["X"]
    assert raw.max() > 6.0                                 # clipping actually did something


def _fake_train_folder(tmp_path, X, y, subjects, n_shifts=9, step=4):
    """Train folder in the BioVid layout: per subject and signal, nine blocks of
    shifted windows (block 4 unshifted), in a different order than the cache."""
    from biosignal_autoaugment.data import SHIFTS_S
    assert len(SHIFTS_S) == n_shifts
    root = tmp_path / "Train"
    rng = np.random.default_rng(1)
    for s in np.unique(subjects):
        idx = np.flatnonzero(subjects == s)
        perm = rng.permutation(len(idx))
        long = np.concatenate([X[idx]] * 3, axis=-1)                # material to shift into
        T = X.shape[-1]
        blocks = [long[perm, :, T + (k - 4) * step: 2 * T + (k - 4) * step] for k in range(n_shifts)]
        tr = np.concatenate(blocks)                                  # (9 * n, 3, T)
        lab = np.tile(y[idx][perm], n_shifts)[:, None]
        for c, sig in enumerate(("GSR", "ECG", "EMG")):
            (root / sig).mkdir(parents=True, exist_ok=True)
            np.savez(root / sig / f"{s}_data.npz", data=tr[:, c, :, None])
            np.savez(root / sig / f"{s}_label.npz", data=lab)
    return root


def test_shifted_windows_match_and_share_normalisation(fake_file, tmp_path):
    from biosignal_autoaugment.data import load_biovid_shifted
    raw = np.load(fake_file)
    train_dir = _fake_train_folder(tmp_path, raw["X"], raw["y"], raw["subject"])
    X, y, groups = load_biovid(fake_file, classes=(0, 4))
    X2, y2, g2, X_shift = load_biovid_shifted(fake_file, train_dir, classes=(0, 4),
                                              cache=tmp_path / "shift.npz")
    assert np.array_equal(X, X2) and np.array_equal(y, y2) and np.array_equal(groups, g2)
    assert X_shift.shape == (len(y), 9) + X.shape[1:]
    np.testing.assert_allclose(X_shift[:, 4], X, atol=1e-6)          # unshifted version = test window
    assert np.abs(X_shift[:, 0] - X).max() > 0.1                     # shifted versions differ
    _, _, _, cached = load_biovid_shifted(fake_file, train_dir, classes=(0, 4), cache=tmp_path / "shift.npz")
    assert np.array_equal(cached, X_shift)


def test_build_partA_from_test_folder(fake_file, tmp_path):
    from biosignal_autoaugment.data import build_partA
    raw = np.load(fake_file)
    root = tmp_path / "Test"
    for s in np.unique(raw["subject"]):
        idx = raw["subject"] == s
        for c, sig in enumerate(("GSR", "ECG", "EMG")):
            (root / sig).mkdir(parents=True, exist_ok=True)
            np.savez(root / sig / f"{s}_data.npz", data=raw["X"][idx][:, c, :, None])
            np.savez(root / sig / f"{s}_label.npz", data=raw["y"][idx][:, None])
    assert build_partA(root, tmp_path / "built.npz") == len(raw["y"])
    built = np.load(tmp_path / "built.npz")
    np.testing.assert_allclose(built["X"], raw["X"], atol=1e-5)
    assert np.array_equal(built["y"], raw["y"]) and np.array_equal(built["subject"], raw["subject"])
