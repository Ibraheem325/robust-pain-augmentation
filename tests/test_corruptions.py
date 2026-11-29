"""Test-time corruptions for the robustness evaluation."""

import numpy as np
import pytest

from biosignal_autoaugment.corruptions import CORRUPTIONS, corrupt, make_noise, signal_power


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    return rng.standard_normal((20, 3, 1152)).astype(np.float32) * np.array([1.0, 2.0, 0.5])[:, None]


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_noise_has_unit_variance(name):
    n = make_noise(name, np.random.default_rng(1), 1152)
    assert abs(n.mean()) < 1e-9 and abs(n.std() - 1) < 1e-9


@pytest.mark.parametrize("name", CORRUPTIONS)
@pytest.mark.parametrize("snr", [20, 5, 0])
def test_requested_snr_is_reached(X, name, snr):
    noisy = corrupt(X, name, snr, seed=3)
    noise_power = signal_power((noisy - X).astype(np.float64))
    measured = 10 * np.log10(signal_power(X.astype(np.float64)) / noise_power)
    assert np.allclose(measured, snr, atol=0.01)


def test_only_selected_channels_change_and_input_is_kept(X):
    before = X.copy()
    noisy = corrupt(X, "motion", 5, channels=[0], seed=0)
    assert np.array_equal(X, before)
    assert not np.allclose(noisy[:, 0], X[:, 0])
    assert np.array_equal(noisy[:, 1:], X[:, 1:])


def test_same_seed_same_noise(X):
    a = corrupt(X, "baseline_wander", 10, seed=[4, 0, 1, 2])
    b = corrupt(X, "baseline_wander", 10, seed=[4, 0, 1, 2])
    c = corrupt(X, "baseline_wander", 10, seed=[5, 0, 1, 2])
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_powerline_is_50_hz():
    n = make_noise("powerline", np.random.default_rng(0), 1152, fs=256)
    freqs = np.fft.rfftfreq(1152, 1 / 256)
    assert abs(freqs[np.abs(np.fft.rfft(n)).argmax()] - 50) < 0.3


def test_baseline_wander_is_slow():
    n = make_noise("baseline_wander", np.random.default_rng(0), 1152, fs=256)
    spectrum = np.abs(np.fft.rfft(n)) ** 2
    freqs = np.fft.rfftfreq(1152, 1 / 256)
    assert spectrum[freqs <= 1].sum() / spectrum.sum() > 0.95
