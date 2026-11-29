import numpy as np
import pytest

from biosignal_autoaugment import OPS, Augmenter
from biosignal_autoaugment.synthetic import make_sample

SINGLE = [n for n, s in OPS.items() if s.kind == "single"]
PAIR = [n for n, s in OPS.items() if s.kind == "pair"]


@pytest.fixture
def sample():
    x, modalities = make_sample(fs=256, duration=5.5, seed=0)
    return x, modalities


def augmenter_for(name, modalities, seed=0):
    """EMG-only channels for ops that are not allowed on all signals."""
    aug = Augmenter(modalities, seed=seed)
    if aug.is_available(name):
        return aug, modalities
    return Augmenter(["emg"] * len(modalities), seed=seed), ["emg"] * len(modalities)


# ------------------------------------------------------------ basic behaviour
@pytest.mark.parametrize("name", SINGLE)
@pytest.mark.parametrize("magnitude", [0.0, 0.5, 1.0])
def test_single_ops_keep_shape_and_input(sample, name, magnitude):
    x, modalities = sample
    aug, _ = augmenter_for(name, modalities)
    original = x.copy()
    out = aug.apply(x, name, magnitude)
    assert out.shape == x.shape
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(x, original)  # input untouched


@pytest.mark.parametrize("name", [n for n in SINGLE if n != "flip"])
def test_magnitude_zero_is_identity(sample, name):
    x, modalities = sample
    aug, _ = augmenter_for(name, modalities)
    np.testing.assert_allclose(aug.apply(x, name, 0.0), x)


@pytest.mark.parametrize("name", [n for n in SINGLE if n not in ("identity", "flip")])
def test_magnitude_one_changes_signal(sample, name):
    x, modalities = sample
    aug, _ = augmenter_for(name, modalities)
    assert not np.allclose(aug.apply(x, name, 1.0), x)


# ------------------------------------------------------------ API
def test_get_returns_equivalent_function(sample):
    x, modalities = sample
    f = Augmenter(modalities, seed=1).get("time_warp")
    direct = Augmenter(modalities, seed=1).apply(x, "time_warp", 0.4)
    np.testing.assert_allclose(f(x, magnitude=0.4), direct)


def test_same_seed_same_result(sample):
    x, modalities = sample
    a = Augmenter(modalities, seed=7).apply(x, "magnitude_warp", 0.6)
    b = Augmenter(modalities, seed=7).apply(x, "magnitude_warp", 0.6)
    np.testing.assert_array_equal(a, b)


def test_errors(sample):
    x, modalities = sample
    aug = Augmenter(modalities)
    with pytest.raises(KeyError):
        aug.get("does_not_exist")
    with pytest.raises(ValueError):
        aug.apply(x, "jitter", 1.5)
    with pytest.raises(ValueError):
        aug.apply(x[:2], "jitter", 0.5)          # wrong channel count
    with pytest.raises(TypeError):
        aug.apply(x, "mixup", 0.5)               # pair op via single API
    with pytest.raises(ValueError):
        Augmenter(["eda", "eeg"])                # unknown modality


# ------------------------------------------------------------ allow-list
def test_flip_skips_eda(sample):
    x, modalities = sample
    out = Augmenter(modalities).apply(x, "flip", 1.0)
    np.testing.assert_array_equal(out[0], x[0])      # EDA untouched
    np.testing.assert_array_equal(out[1:], -x[1:])   # ECG, EMG flipped


# ------------------------------------------------------------ synchronisation
@pytest.mark.parametrize("name", [n for n, s in OPS.items() if s.synced])
def test_time_ops_are_synced(sample, name):
    """Identical channels must stay identical after a time operation."""
    x, _ = sample
    same = np.stack([x[2]] * 3)
    aug = Augmenter(["emg"] * 3, seed=3)
    out = aug.apply(same, name, 1.0)
    np.testing.assert_allclose(out[0], out[1])
    np.testing.assert_allclose(out[0], out[2])


def test_time_warp_keeps_endpoints(sample):
    x, modalities = sample
    out = Augmenter(modalities, seed=0).apply(x, "time_warp", 1.0)
    np.testing.assert_allclose(out[:, [0, -1]], x[:, [0, -1]])


# ------------------------------------------------------------ pairwise
def test_mixup_label_between_inputs(sample):
    x1, modalities = sample
    x2, _ = make_sample(pain=False, seed=1)
    aug = Augmenter(modalities, seed=0)
    x, y = aug.apply_pair(x1, 1.0, x2, 0.0, "mixup", 1.0)
    assert x.shape == x1.shape
    assert 0.0 <= float(y) <= 1.0


def test_modmix_swaps_whole_modalities(sample):
    x1, modalities = sample
    x2, _ = make_sample(pain=False, seed=1)
    aug = Augmenter(modalities, seed=0)
    x, y = aug.apply_pair(x1, 1.0, x2, 0.0, "modmix", 1.0)  # swap 2 of 3
    from_x2 = [np.array_equal(x[c], x2[c]) for c in range(3)]
    from_x1 = [np.array_equal(x[c], x1[c]) for c in range(3)]
    assert all(a or b for a, b in zip(from_x1, from_x2))
    assert sum(from_x2) == 2
    assert float(y) == pytest.approx(1 / 3)  # 1 of 3 modalities is "pain"


def test_cutmix_replaces_one_synchronised_segment(sample):
    x1, modalities = sample
    x2, _ = make_sample(pain=False, seed=1)
    aug = Augmenter(modalities, seed=0)
    for _ in range(20):
        x, y = aug.apply_pair(x1, 1.0, x2, 0.0, "cutmix_short", 1.0)
        assert x.shape == x1.shape
        from_x2 = (x == x2) & (x != x1)
        cols = from_x2.all(axis=0)
        assert (from_x2.any(axis=0) == cols).all()                 # same segment in every channel
        assert ((x == x1) | cols).all()                            # the rest is unchanged
        idx = np.flatnonzero(cols)
        if idx.size:
            assert idx[-1] - idx[0] + 1 == idx.size                # one contiguous segment
        assert float(y) == pytest.approx(1 - cols.mean())          # label = share of x1 kept


def test_cutmix_short_caps_the_segment(sample):
    x1, modalities = sample
    x2, _ = make_sample(pain=False, seed=1)
    aug = Augmenter(modalities, seed=0)
    for _ in range(50):
        x, y = aug.apply_pair(x1, 1.0, x2, 0.0, "cutmix_short", 1.0)
        cols = ((x == x2) & (x != x1)).all(axis=0)
        assert cols.mean() <= 0.3 + 1e-9
        assert float(y) == pytest.approx(1 - cols.mean())


@pytest.mark.parametrize("name", PAIR)
def test_pair_magnitude_zero_is_identity(sample, name):
    x1, modalities = sample
    x2, _ = make_sample(pain=False, seed=1)
    x, y = Augmenter(modalities).apply_pair(x1, 1.0, x2, 0.0, name, 0.0)
    np.testing.assert_array_equal(x, x1)
    assert float(y) == 1.0
