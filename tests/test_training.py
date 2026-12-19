"""Training pipeline tests on tiny synthetic data (skipped if PyTorch is missing)."""

import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from biosignal_autoaugment import Augmenter
from biosignal_autoaugment.models import Conv1D
from biosignal_autoaugment.synthetic import make_sample
from biosignal_autoaugment.training import (SignalDataset, SingleOp, TrainConfig, accuracy,
                                            load_results, macro_f1, run_loso, summarize)

FAST = TrainConfig(epochs=2, batch_size=8, device="cpu")


@pytest.fixture
def tiny_data():
    """3 subjects x 8 samples: pain / no-pain synthetic windows (length 1152)."""
    X, y, groups = [], [], []
    for s in range(3):
        for i in range(8):
            x, _ = make_sample(fs=256, duration=4.5, pain=bool(i % 2), seed=100 * s + i)
            X.append(x); y.append(i % 2); groups.append(f"s{s}")
    return np.array(X, dtype=np.float32), np.array(y), np.array(groups)


def test_model_output_shape():
    out = Conv1D(in_channels=3, n_classes=2)(torch.zeros(4, 3, 1152))
    assert out.shape == (4, 2)


def test_dataset_applies_policy(tiny_data):
    X, y, _ = tiny_data
    policy = SingleOp(Augmenter(["eda", "ecg", "emg"], seed=0), "jitter", 1.0)
    xb, yb = SignalDataset(X, y, policy)[0]
    assert xb.shape == (3, 1152) and xb.dtype == torch.float32
    assert not torch.allclose(xb, torch.as_tensor(X[0]))       # augmented
    raw, _ = SignalDataset(X, y)[0]
    assert torch.allclose(raw, torch.as_tensor(X[0]))           # no policy = unchanged


def test_metrics():
    assert accuracy([0, 1, 1, 0], [0, 1, 0, 0]) == 0.75
    assert macro_f1([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert macro_f1([0, 0, 1, 1], [0, 0, 0, 0]) == pytest.approx((2 / 3 + 0) / 2)
    mean, half = summarize([{"accuracy": 0.8, "macro_f1": 0.8}, {"accuracy": 0.6, "macro_f1": 0.6}])["accuracy"]
    assert mean == pytest.approx(0.7) and half > 0


def test_loso_runs_saves_and_resumes(tiny_data, tmp_path):
    X, y, groups = tiny_data
    csv_path = str(tmp_path / "results.csv")
    rows = run_loso(X, y, groups, lambda: Conv1D(), cfg=FAST, results_csv=csv_path, verbose=False)
    assert [r["subject"] for r in rows] == ["s0", "s1", "s2"]
    assert all(0.0 <= r["accuracy"] <= 1.0 for r in rows)
    assert len(load_results(csv_path)) == 3
    again = run_loso(X, y, groups, lambda: Conv1D(), cfg=FAST, results_csv=csv_path, verbose=False)
    assert again == []                                         # all folds already done


def test_resume_with_numeric_subject_ids(tiny_data, tmp_path):
    """PainMonit uses integer subject IDs; the CSV stores them as text. A restart
    must still skip finished subjects and write no duplicates (also for robustness)."""
    X, y, _ = tiny_data
    groups = np.repeat(np.arange(3), 8)
    csv_path = str(tmp_path / "results.csv")
    kw = dict(cfg=FAST, results_csv=csv_path, verbose=False, robustness={"all": [0, 1, 2]})
    run_loso(X, y, groups, lambda: Conv1D(), subjects=[0], **kw)
    again = run_loso(X, y, groups, lambda: Conv1D(), **kw)
    assert [r["subject"] for r in again] == [1, 2]              # subject 0 skipped
    assert [r["subject"] for r in load_results(csv_path)] == ["0", "1", "2"]
    with open(csv_path[:-4] + "_robust.csv", newline="") as f:
        robust_subjects = [row["subject"] for row in csv.DictReader(f)]
    counts = {sub: robust_subjects.count(sub) for sub in set(robust_subjects)}
    assert counts == {"0": 20, "1": 20, "2": 20}               # 4 corruptions x 5 SNRs, none written twice


def test_loso_with_augmentation_and_subset(tiny_data):
    X, y, groups = tiny_data
    policy = SingleOp(Augmenter(["eda", "ecg", "emg"], seed=0), "window_warp", 0.5)
    rows = run_loso(X, y, groups, lambda: Conv1D(), transform=policy, cfg=FAST,
                    subjects=["s1"], verbose=False)
    assert len(rows) == 1 and rows[0]["subject"] == "s1"


def test_same_seed_same_result(tiny_data):
    X, y, groups = tiny_data
    a = run_loso(X, y, groups, lambda: Conv1D(), cfg=FAST, subjects=["s0"], verbose=False)
    b = run_loso(X, y, groups, lambda: Conv1D(), cfg=FAST, subjects=["s0"], verbose=False)
    assert a[0]["final_train_loss"] == pytest.approx(b[0]["final_train_loss"])


# ------------------------------------------------------------ new policies
from biosignal_autoaugment.training import PairOp, RandAugment, TrivialAugment, compare_runs, run_experiment

MODS = ["eda", "ecg", "emg"]


def test_trivialaugment_varies_strength(tiny_data):
    X, _, _ = tiny_data
    ta = TrivialAugment(Augmenter(["eda"], seed=0), ops=["jitter"])
    x = X[0][:1]
    diffs = {round(float(np.abs(ta(x) - x).mean()), 4) for _ in range(20)}
    assert len(diffs) > 5                                          # random strength each call


def test_pairop_soft_labels(tiny_data):
    X, y, _ = tiny_data
    for name in ["mixup", "modmix", "cutmix_short"]:
        pair = PairOp(Augmenter(MODS, seed=0), name, 1.0)
        xb, yb = pair(X[:8], y[:8])
        assert xb.shape == X[:8].shape and yb.shape == (8, 2)
        np.testing.assert_allclose(yb.sum(axis=1), 1.0)            # valid probabilities
    with pytest.raises(ValueError):
        PairOp(Augmenter(MODS), "jitter", 0.5)
    same = PairOp(Augmenter(MODS, seed=0), "cutmix_short", 1.0, same_class=True)
    xb, yb = same(X[:8], y[:8])
    np.testing.assert_allclose(yb, np.eye(2)[y[:8]])               # same-class pairing keeps the label


def test_loso_with_pair_transform(tiny_data):
    X, y, groups = tiny_data
    pair = PairOp(Augmenter(MODS, seed=0), "mixup", 0.5)
    rows = run_loso(X, y, groups, lambda: Conv1D(), cfg=FAST, subjects=["s0"],
                    pair_transform=pair, verbose=False)
    assert len(rows) == 1


def test_parallel_workers_reproducible(tiny_data):
    X, y, groups = tiny_data
    cfg = TrainConfig(epochs=2, batch_size=8, device="cpu", num_workers=2)
    runs = [run_loso(X, y, groups, lambda: Conv1D(),
                     transform=RandAugment(Augmenter(MODS, seed=0), 1, 0.5),
                     cfg=cfg, subjects=["s0"], verbose=False)[0]["final_train_loss"] for _ in range(2)]
    assert runs[0] == pytest.approx(runs[1])


def test_regularised_config_runs(tiny_data):
    X, y, groups = tiny_data
    cfg = TrainConfig(epochs=1, batch_size=8, device="cpu", weight_decay=1e-3)
    rows = run_loso(X, y, groups, lambda: Conv1D(dropout=0.5), cfg=cfg, subjects=["s0"], verbose=False)
    assert len(rows) == 1


def test_duplicates_are_prevented_and_ignored(tiny_data, tmp_path):
    X, y, groups = tiny_data
    path = tmp_path / "r.csv"
    run_loso(X, y, groups, lambda: Conv1D(), cfg=FAST, subjects=["s0"], results_csv=str(path), verbose=False)
    with open(path) as f:
        lines = f.readlines()
    with open(path, "a") as f:
        f.write(lines[-1])                                        # simulate a duplicate row
    with pytest.warns(UserWarning):
        assert len(load_results(str(path))) == 1


def test_experiment_and_comparison(tiny_data, tmp_path):
    X, y, groups = tiny_data
    run_experiment("base", X, y, groups, lambda: Conv1D(), cfg=FAST, results_dir=str(tmp_path), verbose=False)
    run_experiment("jit", X, y, groups, lambda: Conv1D(),
                   transform=SingleOp(Augmenter(MODS, seed=0), "jitter", 0.5),
                   cfg=FAST, results_dir=str(tmp_path), verbose=False)
    table = compare_runs(str(tmp_path), baseline="base")
    assert set(table["run"]) == {"base", "jit"} and (table["folds"] == 3).all()


# ------------------------------------------------------------ AutoDA (Yang et al.)
from biosignal_autoaugment.training import AutoDA


def test_autoda_forward_keeps_value_and_passes_gradients(tiny_data):
    X, _, _ = tiny_data
    auto = AutoDA(Augmenter(MODS, seed=0), seed=0)
    torch.manual_seed(0)
    for _ in range(20):                                             # find a batch with an applied op
        k, mask, p_st, w_st = auto.sample()
        if mask.any():
            break
    xb = torch.as_tensor(auto.augment(X[:4], k, mask), dtype=torch.float32)
    out = auto(xb, k, mask, p_st, w_st)
    torch.testing.assert_close(out, xb)                            # value unchanged
    out.sum().backward()
    assert auto.weights.grad is not None and auto.weights.grad.abs().sum() > 0
    assert auto.probabilities.grad.abs().sum() > 0
    assert auto.magnitudes.grad[k][torch.as_tensor(mask)].abs().sum() > 0


def test_autoda_resets_each_fold():
    auto = AutoDA(Augmenter(MODS, seed=0), seed=0)
    with torch.no_grad():
        auto.magnitudes.fill_(0.9)
    auto.reseed(5)
    assert torch.allclose(auto.magnitudes, torch.full_like(auto.magnitudes, 0.5))


def test_autoda_delta_estimator_keeps_value(tiny_data):
    X, _, _ = tiny_data
    auto = AutoDA(Augmenter(MODS, seed=0), seed=0, estimator="delta")
    torch.manual_seed(0)
    for _ in range(20):
        k, mask, p_st, w_st = auto.sample()
        if mask.any():
            break
    x0 = torch.as_tensor(X[:4]); xa = torch.as_tensor(auto.augment(X[:4], k, mask), dtype=torch.float32)
    out = auto(xa, k, mask, p_st, w_st, x_orig=x0)
    torch.testing.assert_close(out, xa, atol=1e-5, rtol=1e-5)
    out.sum().backward()
    assert auto.magnitudes.grad is not None


def test_conv1d_without_batchnorm_and_history(tiny_data):
    X, y, groups = tiny_data
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in Conv1D(batchnorm=False).modules())
    auto = AutoDA(Augmenter(MODS, seed=0), n_subpolicies=6, seed=0)
    run_loso(X, y, groups, lambda: Conv1D(), transform=auto, cfg=FAST, subjects=["s0"], verbose=False)
    assert len(auto.history) == FAST.epochs + 1                     # before training + each epoch


def test_gradient_snr_runs(tiny_data):
    from biosignal_autoaugment.training import autoda_gradient_snr
    X, y, _ = tiny_data
    r = autoda_gradient_snr(X, y, MODS, steps=5, warmup_epochs=1, batch_size=8, device="cpu")
    assert set(r) == {"weights", "probabilities", "magnitudes", "reference_model", "noise_level"}


# ------------------------------------------------------------ validation-based pool search


@pytest.fixture
def six_subjects():
    X, y, g = [], [], []
    for s in range(6):
        for i in range(6):
            x, _ = make_sample(fs=256, duration=4.5, pain=bool(i % 2), seed=100 * s + i)
            X.append(x); y.append(i % 2); g.append(f"s{s}")
    return np.array(X, dtype=np.float32), np.array(y), np.array(g)


def test_validation_hypergradient_restores_weights(tiny_data):
    from biosignal_autoaugment.training.autoda import validation_hypergradient
    X, y, _ = tiny_data
    model = Conv1D(in_channels=3)
    auto = AutoDA(Augmenter(MODS, seed=0), seed=0, estimator="delta")
    before = [p.detach().clone() for p in model.parameters()]
    k, mask, p_st, w_st = auto.sample()
    x0 = torch.as_tensor(X[:8]); xa = torch.as_tensor(auto.augment(X[:8], k, mask), dtype=torch.float32)
    hg = validation_hypergradient(model, auto, auto(xa, k, mask, p_st, w_st, x_orig=x0),
                                  torch.as_tensor(y[:8]), torch.as_tensor(X[8:16]), torch.as_tensor(y[8:16]))
    assert len(hg) == 3 and all(torch.isfinite(g).all() for g in hg)
    for b, p in zip(before, model.parameters()):
        torch.testing.assert_close(b, p.detach())                   # weights restored


def test_gradient_snr_validation_objective(tiny_data):
    from biosignal_autoaugment.training import autoda_gradient_snr
    X, y, g = tiny_data
    r = autoda_gradient_snr(X, y, MODS, estimator="delta", steps=5, warmup_epochs=1, batch_size=4,
                            device="cpu", objective="val", groups=g)
    assert set(r) == {"weights", "probabilities", "magnitudes", "reference_model", "noise_level"}


# ------------------------------------------------------------ RELAX (DADA's estimator)


def test_late_fusion_model(tiny_data):
    from biosignal_autoaugment.models import LateFusionCNN
    X, y, groups = tiny_data
    model = LateFusionCNN()
    out = model(torch.as_tensor(X[:4]))
    assert out.shape == (4, 2)
    torch.testing.assert_close(out.exp().sum(1), torch.ones(4))      # fused probabilities
    w = model.fusion_weights()
    assert set(w) == {"eda", "emg", "ecg"} and sum(w.values()) == pytest.approx(1.0)
    # the EMG branch must only see the EMG channel
    x = torch.as_tensor(X[:2]); x2 = x.clone(); x2[:, 2] += 5.0
    model.eval()
    logits, logits2 = model.branch_logits(x), model.branch_logits(x2)
    torch.testing.assert_close(logits["eda"], logits2["eda"])
    torch.testing.assert_close(logits["ecg"], logits2["ecg"])
    assert not torch.allclose(logits["emg"], logits2["emg"])
    before = model.fusion_scores.detach().clone()
    rows = run_loso(X, y, groups, lambda: model, cfg=FAST, subjects=["s0"], verbose=False)
    assert np.isfinite(rows[0]["final_train_loss"])
    assert not torch.equal(before, model.fusion_scores.detach())     # weights are trained


def test_late_fusion_two_signals_and_no_batchnorm(tiny_data):
    from biosignal_autoaugment.models import LateFusionCNN
    X, y, _ = tiny_data
    model = LateFusionCNN(modalities=("eda", "ecg"))
    assert set(model.fusion_weights()) == {"eda", "ecg"}
    assert model(torch.as_tensor(X[:4, :2])).shape == (4, 2)
    assert np.isfinite(model.loss(torch.as_tensor(X[:4, :2]), torch.as_tensor(y[:4])).item())
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in LateFusionCNN(batchnorm=False).modules())
    with pytest.raises(ValueError):
        LateFusionCNN(modalities=("eda",))


# ------------------------------------------------------------ robustness evaluation
from biosignal_autoaugment.training import compare_robustness


def test_robustness_rows_written_resumed_and_compared(tiny_data, tmp_path):
    X, y, groups = tiny_data
    targets = {"all": [0, 1, 2], "eda": [0]}
    for name, policy in [("base", None), ("jit", SingleOp(Augmenter(MODS, seed=0), "jitter", 0.5))]:
        run_experiment(name, X, y, groups, lambda: Conv1D(), transform=policy, cfg=FAST,
                       results_dir=str(tmp_path), verbose=False, robustness=targets)
    rows = list(csv.DictReader(open(tmp_path / "base_robust.csv")))
    assert len(rows) == 3 * 2 * 4 * 5                         # subjects x targets x corruptions x SNRs
    run_experiment("base", X, y, groups, lambda: Conv1D(), cfg=FAST,
                   results_dir=str(tmp_path), verbose=False, robustness=targets)
    assert len(list(csv.DictReader(open(tmp_path / "base_robust.csv")))) == len(rows)   # nothing added
    summary, detail = compare_robustness(str(tmp_path), ["base", "jit"], reference="base")
    ref = summary.set_index("run").loc["base"]
    assert ref["mCE"] == pytest.approx(100) and ref["subjects"] == 3
    assert len(detail) == 2 * 4 * 5
    summary_eda, _ = compare_robustness(str(tmp_path), ["base", "jit"], reference="base", target="eda")
    assert len(summary_eda) == 2


def test_split_run_merges_to_full_run(tiny_data, tmp_path):
    from biosignal_autoaugment.training import merge_parts, split_subjects
    X, y, groups = tiny_data
    T = {"all": [0, 1, 2]}
    run_experiment("full", X, y, groups, lambda: Conv1D(), cfg=FAST, results_dir=str(tmp_path),
                   verbose=False, robustness=T)
    parts = split_subjects(groups, 2)
    assert sorted(sum(parts, [])) == sorted(set(groups))
    for k, subj in enumerate(parts):
        run_experiment(f"split_part{k + 1}of2", X, y, groups, lambda: Conv1D(), cfg=FAST,
                       results_dir=str(tmp_path), verbose=False, robustness=T, subjects=subj)
    assert merge_parts(str(tmp_path), "split", 2) == 3
    full = {r["subject"]: r["accuracy"] for r in load_results(tmp_path / "full.csv")}
    split = {r["subject"]: r["accuracy"] for r in load_results(tmp_path / "split.csv")}
    assert full == split                                   # same seeds per subject
    assert len(list(csv.DictReader(open(tmp_path / "split_robust.csv")))) == 3 * 4 * 5


# ------------------------------------------------------------ worst-case selection (MaxUp)
from biosignal_autoaugment.training import WorstOfK


def test_worst_of_k_candidates_and_selection(tiny_data):
    X, y, _ = tiny_data
    policy = WorstOfK(TrivialAugment(Augmenter(MODS, seed=0)), k=4)
    cand = policy(X[0])
    assert cand.shape == (4,) + X[0].shape
    assert not all(np.array_equal(cand[0], c) for c in cand[1:])      # different draws

    class Fixed(torch.nn.Module):                                      # logits favour class 0 for small inputs
        def forward(self, x):
            s = x.abs().mean(dim=(1, 2))
            return torch.stack([-s, s], dim=1)
    xb = torch.stack([torch.full((3, 8), v) for v in (0.1, 0.5, 2.0, 1.0)]).unsqueeze(0)   # 1 sample, K = 4
    picked = policy.select(Fixed(), xb, torch.tensor([0]), "cpu")      # true class 0 -> hardest = largest input
    assert torch.allclose(picked[0], torch.full((3, 8), 2.0))


def test_worst_of_k_in_loso_with_robustness(tiny_data, tmp_path):
    X, y, groups = tiny_data
    policy = WorstOfK(TrivialAugment(Augmenter(MODS, seed=0)), k=3)
    run_experiment("wok", X, y, groups, lambda: Conv1D(), transform=policy, cfg=FAST,
                   results_dir=str(tmp_path), verbose=False, robustness={"all": [0, 1, 2]})
    assert len(load_results(tmp_path / "wok.csv")) == 3
    assert len(list(csv.DictReader(open(tmp_path / "wok_robust.csv")))) == 3 * 4 * 5


def test_trivialaugment_min_magnitude():
    ta = TrivialAugment(Augmenter(MODS, seed=0), min_magnitude=0.5)
    rng = np.random.default_rng(0)
    mags = [ta.draw(rng)[1] for _ in range(200)]
    assert min(mags) >= 0.5 and max(mags) <= 1.0 and len(set(mags)) > 5


# ------------------------------------------------------------ consistency and loss-guided policies
from biosignal_autoaugment.training import AugMaxLite, Consistency
from biosignal_autoaugment.training.policies import _jensen_shannon


def test_jensen_shannon_zero_for_equal_and_positive_otherwise():
    p = torch.tensor([[0.7, 0.3], [0.2, 0.8]])
    q = torch.tensor([[0.1, 0.9], [0.6, 0.4]])
    assert _jensen_shannon([p, p, p]).item() < 1e-6
    assert _jensen_shannon([p, q]).item() > 0.01


@pytest.mark.parametrize("make", [
    lambda: Consistency(TrivialAugment(Augmenter(MODS, seed=0)), n_aug=2),
    lambda: Consistency(TrivialAugment(Augmenter(MODS, seed=0)), n_aug=2, ce_on="all"),
    lambda: AugMaxLite(TrivialAugment(Augmenter(MODS, seed=0)), k=3, steps=2)])
def test_new_policies_shapes_and_loss(tiny_data, make):
    X, y, _ = tiny_data
    policy = make()
    cand = policy(X[0])
    assert cand.ndim == 3 and cand.shape[1:] == X[0].shape
    xb = torch.as_tensor(np.stack([policy(x) for x in X[:4]]), dtype=torch.float32)
    model = Conv1D()
    if getattr(policy, "custom_loss", False):
        loss = policy.compute_loss(model, xb, torch.as_tensor(y[:4]), "cpu")
        loss.backward()
        assert loss.ndim == 0 and torch.isfinite(loss)
    else:
        picked = policy.select(model, xb, torch.as_tensor(y[:4]), "cpu")
        assert picked.shape == (4,) + X[0].shape


def test_consistency_ce_on_all_is_mean_loss_over_versions(tiny_data):
    from biosignal_autoaugment.training.loso import model_loss
    X, y, _ = tiny_data
    policy = Consistency(TrivialAugment(Augmenter(MODS, seed=0)), n_aug=2, weight=0.0, ce_on="all")
    xb = torch.as_tensor(np.stack([policy(x) for x in X[:4]]), dtype=torch.float32)
    yb = torch.as_tensor(y[:4])
    model = Conv1D().eval()                                         # deterministic forward
    with torch.no_grad():
        loss = policy.compute_loss(model, xb, yb, "cpu")
        per_view = [model_loss(model, xb[:, i], yb) for i in range(3)]
        clean = Consistency(policy.base, n_aug=2, weight=0.0).compute_loss(model, xb, yb, "cpu")
    assert torch.allclose(loss, torch.stack(per_view).mean(), atol=1e-5)
    assert torch.allclose(clean, per_view[0], atol=1e-5)
    with pytest.raises(ValueError):
        Consistency(policy.base, ce_on="aug")


def test_augmax_lite_blend_is_convex_and_keeps_shape(tiny_data):
    X, y, _ = tiny_data
    policy = AugMaxLite(TrivialAugment(Augmenter(MODS, seed=0)), k=3, steps=2)
    xb = torch.as_tensor(np.stack([policy(x) for x in X[:4]]), dtype=torch.float32)
    assert xb.shape[1] == 4                                         # clean + 3 candidates
    model = Conv1D()
    out = policy.blend(model, xb, torch.as_tensor(y[:4]), "cpu")
    assert out.shape == (4,) + X[0].shape and model.training        # mode restored
    same = xb[:, :1].expand(-1, 4, -1, -1)                          # all candidates = clean window
    assert torch.allclose(policy.blend(model, same, torch.as_tensor(y[:4]), "cpu"), xb[:, 0], atol=1e-5)
    assert all(p.grad is None for p in model.parameters())          # search does not touch the model
    w = torch.tensor([[1.0, 0.0, 0.0]] * 4)
    assert torch.allclose(AugMaxLite.mix(xb[:, 0], xb[:, 1:], w, torch.zeros(4)), xb[:, 1])
    x, wf, mf = policy.blend(model, xb, torch.as_tensor(y[:4]), "cpu", return_weights=True)
    assert wf.shape == (4, 3) and mf.shape == (4,)
    assert torch.allclose(wf.sum(1), torch.ones(4), atol=1e-5) and ((mf > 0) & (mf < 1)).all()
    assert torch.allclose(AugMaxLite.mix(xb[:, 0], xb[:, 1:], wf, mf), x, atol=1e-5)


def test_trivialaugment_chain(tiny_data):
    X, _, _ = tiny_data
    with pytest.raises(ValueError):
        TrivialAugment(Augmenter(MODS, seed=0), n_ops=0)
    one = TrivialAugment(Augmenter(MODS, seed=0))
    two = TrivialAugment(Augmenter(MODS, seed=0), n_ops=2)
    assert "n_ops=2" in repr(two) and "n_ops" not in repr(one)
    assert two(X[0]).shape == X[0].shape
    calls = []
    two.augmenter.apply = lambda x, name, m: calls.append(name) or x
    two(X[0])
    assert len(calls) == 2


@pytest.mark.parametrize("name,make", [
    ("cons", lambda: Consistency(TrivialAugment(Augmenter(MODS, seed=0)))),
    ("amax", lambda: AugMaxLite(TrivialAugment(Augmenter(MODS, seed=0)), k=2, steps=2))])
def test_new_policies_in_loso_with_robustness(tiny_data, tmp_path, name, make):
    X, y, groups = tiny_data
    run_experiment(name, X, y, groups, lambda: Conv1D(), transform=make(), cfg=FAST,
                   results_dir=str(tmp_path), verbose=False, robustness={"all": [0, 1, 2]})
    assert len(load_results(tmp_path / f"{name}.csv")) == 3
    assert len(list(csv.DictReader(open(tmp_path / f"{name}_robust.csv")))) == 3 * 4 * 5
    if name == "amax":
        import json
        recs = [json.loads(line) for line in open(tmp_path / "amax_policy.jsonl")]
        assert len(recs) == 3 and 0 < recs[0]["mean_clean_share"] < 1 and recs[0]["steps"] > 0




def test_fusion_lr_and_fusion_log(tiny_data, tmp_path):
    import json
    from biosignal_autoaugment.models import LateFusionCNN
    X, y, groups = tiny_data
    moved = {}
    for fusion_lr in (None, 0.1):
        torch.manual_seed(0)
        model = LateFusionCNN()
        cfg = TrainConfig(epochs=2, batch_size=8, device="cpu", lr=1e-5, fusion_lr=fusion_lr)
        run_loso(X, y, groups, lambda: model, cfg=cfg, subjects=["s0"], verbose=False)
        moved[fusion_lr] = model.fusion_scores.detach().abs().max().item()
    assert moved[None] < 1e-3 < moved[0.1]          # at lr 1e-5 the weights barely move
    path = str(tmp_path / "fusion.csv")
    cfg = TrainConfig(epochs=1, batch_size=8, device="cpu")
    run_loso(X, y, groups, lambda: LateFusionCNN(), cfg=cfg, results_csv=path, verbose=False)
    run_loso(X, y, groups, lambda: LateFusionCNN(), cfg=cfg, results_csv=path, verbose=False)   # resume
    recs = [json.loads(line) for line in open(path[:-4] + "_fusion.jsonl")]
    assert [r["subject"] for r in recs] == ["s0", "s1", "s2"]
    for r in recs:
        assert set(r["weights"]) == set(r["branch_accuracy"]) == {"eda", "emg", "ecg"}
        assert sum(r["weights"].values()) == pytest.approx(1.0)
        assert all(0.0 <= a <= 1.0 for a in r["branch_accuracy"].values())
