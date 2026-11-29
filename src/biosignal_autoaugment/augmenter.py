"""Augmenter: one entry point for every augmentation, called by name.

Example
-------
>>> aug = Augmenter(modalities=["eda", "ecg", "emg"], seed=0)
>>> aug.list_ops()                      # operations valid for these signals
>>> warp = aug.get("time_warp")         # returns the function
>>> x_aug = warp(x, magnitude=0.3)      # x: (channels, time)
>>> x_aug = aug.apply(x, "jitter", 0.5)
>>> x_mix, y_mix = aug.apply_pair(x1, y1, x2, y2, "mixup", 0.25)
"""

from functools import partial

import numpy as np

from .config import MODALITIES, OPS


class Augmenter:
    def __init__(self, modalities, seed=None, ops=None):
        """
        modalities: one name per channel, e.g. ["eda", "ecg", "emg"].
                    Repeat a name for several channels of one signal,
                    e.g. ["eda", "ecg", "emg", "emg", "emg"].
        seed:       makes the random choices reproducible.
        ops:        optional custom pool (dict of OpSpec); defaults to config.OPS.
        """
        unknown = set(modalities) - set(MODALITIES)
        if unknown:
            raise ValueError(f"Unknown modalities {sorted(unknown)}; use {MODALITIES}")
        self.modalities = list(modalities)
        self.rng = np.random.default_rng(seed)
        self.ops = dict(OPS if ops is None else ops)
        # channel indices of each modality, in order of first appearance
        names = list(dict.fromkeys(self.modalities))
        self.groups = [[i for i, m in enumerate(self.modalities) if m == n] for n in names]

    # ------------------------------------------------------------------ queries
    def is_available(self, name):
        """Can this operation be used for the configured channels?

        Per-channel operations need at least one allowed channel.
        Synced (time) operations need ALL channels allowed, otherwise
        the signals would lose their alignment.
        """
        spec = self._spec(name)
        allowed = [m in spec.allowed for m in self.modalities]
        return all(allowed) if spec.synced else any(allowed)

    def list_ops(self, kind=None):
        """Names of the operations usable with these modalities.

        kind: None (all), "single" or "pair".
        """
        return [n for n, s in self.ops.items()
                if (kind is None or s.kind == kind) and self.is_available(n)]

    def describe(self, name):
        """Human-readable summary of one operation."""
        s = self._spec(name)
        return (f"{s.name}: kind={s.kind}, magnitude 0->1 maps {s.low} -> {s.high}, "
                f"allowed={sorted(s.allowed)}, synced={s.synced}. {s.note}")

    # --------------------------------------------------------------- the API
    def get(self, name):
        """Return the operation as a function.

        Single ops:  f(x, magnitude)                   -> x_aug
        Pair ops:    f(x1, y1, x2, y2, magnitude)      -> (x_aug, y_aug)
        """
        spec = self._spec(name)
        if spec.kind == "pair":
            return partial(self.apply_pair, name=name)
        return partial(self.apply, name=name)

    def apply(self, x, name, magnitude):
        """Apply a single-sample operation. The input is never modified."""
        spec = self._spec(name, kind="single")
        x = self._check_x(x)
        self._check_magnitude(magnitude)
        if not self.is_available(name):
            raise ValueError(f"'{name}' is not allowed for modalities {self.modalities}")
        value = spec.value(magnitude)
        if spec.synced:
            return spec.fn(x, value, self.rng)
        mask = np.array([m in spec.allowed for m in self.modalities])
        out = x.copy()
        out[mask] = spec.fn(x[mask], value, self.rng)
        return out

    def apply_pair(self, x1, y1, x2, y2, name, magnitude):
        """Apply a pairwise operation; returns (x, y) with a soft label."""
        spec = self._spec(name, kind="pair")
        x1, x2 = self._check_x(x1), self._check_x(x2)
        self._check_magnitude(magnitude)
        return spec.fn(x1, y1, x2, y2, spec.value(magnitude), self.rng, self.groups)

    # --------------------------------------------------------------- helpers
    def _spec(self, name, kind=None):
        if name not in self.ops:
            raise KeyError(f"Unknown operation '{name}'. Available: {list(self.ops)}")
        spec = self.ops[name]
        if kind is not None and spec.kind != kind:
            method = "apply_pair" if spec.kind == "pair" else "apply"
            raise TypeError(f"'{name}' is a {spec.kind} operation; use {method}()")
        return spec

    def _check_x(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[0] != len(self.modalities):
            raise ValueError(f"Expected shape (channels={len(self.modalities)}, time), got {x.shape}")
        return x

    @staticmethod
    def _check_magnitude(m):
        if not 0.0 <= m <= 1.0:
            raise ValueError(f"magnitude must be in [0, 1], got {m}")
