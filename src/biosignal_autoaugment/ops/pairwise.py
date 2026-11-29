"""Pairwise operations: they combine two samples and their labels.

Signature:
    op(x1, y1, x2, y2, value, rng, groups) -> (x, y)
x1, x2: (channels, time). y1, y2: numbers or one-hot arrays (soft labels
come out). `groups` lists the channel indices of each modality, e.g.
[[0], [1], [2]] for EDA, ECG, EMG.
"""

import numpy as np


def mixup(x1, y1, x2, y2, alpha, rng, groups=None):
    """Blend two samples: x = lam*x1 + (1-lam)*x2, same for the labels.

    lam ~ Beta(alpha, alpha) (Zhang et al., 2018). The BioVid EDA study by
    Shantharam & Schwenker (2024) found alpha = 0.1 best.
    """
    if alpha <= 0:
        return x1.copy(), np.asarray(y1, dtype=float)
    lam = rng.beta(alpha, alpha)
    x = lam * x1 + (1 - lam) * x2
    y = lam * np.asarray(y1, dtype=float) + (1 - lam) * np.asarray(y2, dtype=float)
    return x, y


def modmix(x1, y1, x2, y2, swap_fraction, rng, groups=None):
    """Swap whole modalities between two samples (ModMix, Erdal et al.).

    k = round(swap_fraction * (n_modalities - 1)) modalities are taken from x2,
    the rest from x1. The label is the modality-weighted mix:
        y = (1 - k/m) * y1 + (k/m) * y2
    which equals the paper's "share of pain modalities" for binary labels.
    """
    n_modalities = len(groups)
    k = int(round(swap_fraction * (n_modalities - 1)))
    if k == 0:
        return x1.copy(), np.asarray(y1, dtype=float)
    swapped = rng.choice(n_modalities, size=k, replace=False)
    x = x1.copy()
    for g in swapped:
        x[groups[g]] = x2[groups[g]]
    share = k / n_modalities
    y = (1 - share) * np.asarray(y1, dtype=float) + share * np.asarray(y2, dtype=float)
    return x, y


def cutmix(x1, y1, x2, y2, alpha, rng, groups=None, max_cut=1.0):
    """Replace a random time segment of x1 by the same segment of x2 (CutMix,
    Yun et al., 2019, for time series). The segment is the same for all
    channels, so the signals stay synchronised.

    lam ~ Beta(alpha, alpha) sets the kept share of x1; the cut segment covers
    round((1 - lam) * T) samples. The label is mixed by the actual cut share:
        y = (1 - cut/T) * y1 + (cut/T) * y2
    alpha = 1 (lam uniform) is the default of the original CutMix.
    max_cut < 1 caps the segment at that share of the window (cut = (1 - lam) * max_cut * T).
    """
    y1 = np.asarray(y1, dtype=float)
    if alpha <= 0:
        return x1.copy(), y1
    lam = rng.beta(alpha, alpha)
    t = x1.shape[-1]
    cut = int(round((1 - lam) * max_cut * t))
    if cut == 0:
        return x1.copy(), y1
    start = int(rng.integers(0, t - cut + 1))
    x = x1.copy()
    x[..., start:start + cut] = x2[..., start:start + cut]
    share = cut / t
    return x, (1 - share) * y1 + share * np.asarray(y2, dtype=float)


def cutmix_short(x1, y1, x2, y2, alpha, rng, groups=None):
    """CutMix with the segment capped at 30 % of the window, so that a pasted
    segment rarely removes or carries the whole pain response."""
    return cutmix(x1, y1, x2, y2, alpha, rng, groups, max_cut=0.3)
