"""Tables from results files (analysis.py)."""

import numpy as np
import pandas as pd
import pytest

from biosignal_autoaugment import analysis as A

SUBJECTS = [f"s{i}" for i in range(12)]


def _write(tmp_path, name, seed, clean, loss, part=None, subjects=SUBJECTS):
    """Results of one run: clean accuracy per subject and the same loss under every corruption and SNR."""
    base = tmp_path / f"{A.BINARY}_{name}_seed{seed}{'' if part is None else f'_part{part}of2'}"
    loss = np.broadcast_to(loss, len(subjects))
    pd.DataFrame({"subject": subjects, "accuracy": clean}).to_csv(f"{base}.csv", index=False)
    rows = [{"subject": s, "target": "all", "corruption": c, "snr": snr, "accuracy": clean - l}
            for s, l in zip(subjects, loss) for c in A.CORRUPTIONS for snr in (20, 15, 10, 5, 0)]
    pd.DataFrame(rows).to_csv(f"{base}_robust.csv", index=False)


def test_holm():
    assert np.allclose(A.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_table_measures_and_parts(tmp_path):
    rng = np.random.default_rng(0)
    for s in (0, 1, 2):
        _write(tmp_path, "noaug", s, 0.8, 0.10 + rng.uniform(0, 0.01, 12), subjects=SUBJECTS)
        for part, subjects in ((1, SUBJECTS[:6]), (2, SUBJECTS[6:])):      # a run split into two parts
            _write(tmp_path, "aug", s, 0.8, 0.05 + rng.uniform(0, 0.01, 6), part=part, subjects=subjects)
    t = A.table(str(tmp_path), ["noaug", "aug"], n_subjects=12)
    assert list(t.index) == ["noaug", "aug"]                         # least robust first
    assert t.loc["noaug", "rel_mce"] == pytest.approx(100)
    assert 45 < t.loc["aug", "rel_mce"] < 55                         # half the additional error
    assert t.loc["noaug", "drop"] == pytest.approx(10.5, abs=0.1)     # loss of 0.10-0.11 under every corruption
    assert t.loc["aug", "drop"] == pytest.approx(5.5, abs=0.1)
    assert t.loc["aug", "clean"] == pytest.approx(80) and t.loc["aug", "p"] < 0.01 and t.loc["aug", "star"]


def test_missing_subjects_are_detected(tmp_path):
    _write(tmp_path, "noaug", 0, 0.8, 0.1, subjects=SUBJECTS[:5])
    with pytest.raises(ValueError):
        A.load_seed(str(tmp_path), "noaug", 0, n_subjects=12)
