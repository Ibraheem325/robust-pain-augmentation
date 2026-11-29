"""Metrics and summaries across LOSO folds."""

import numpy as np
from scipy import stats


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true, y_pred):
    """F1 per class, averaged (classes with no true and no predicted samples are skipped)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for c in np.union1d(y_true, y_pred):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(scores))


def summarize(rows, keys=("accuracy", "macro_f1")):
    """Mean and 95% confidence interval over folds (one value per subject).

    Returns {"accuracy": (mean, ci_half_width), ...}; report as mean ± ci.
    """
    out = {}
    for k in keys:
        v = np.array([float(r[k]) for r in rows])
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
        out[k] = (float(v.mean()), float(half))
    return out
