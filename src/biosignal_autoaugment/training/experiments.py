"""Convenience layer: run a named experiment, and compare all results.

    run_experiment("conv1d_all_jitter_m0.3", X, y, groups, ...)
        -> trains all LOSO folds, saves <results_dir>/<name>.csv, prints a summary line
    compare_runs(results_dir, baseline="conv1d_noaug")
        -> table of every run: mean ± 95% CI, training loss, and a paired
           comparison with the baseline (gain, subjects better/worse, Wilcoxon p)
"""

import glob
import os
import time

import numpy as np
from scipy import stats

from .loso import TrainConfig, load_results, model_loss, run_loso
from .metrics import summarize


def run_experiment(name, X, y, groups, make_model, transform=None, pair_transform=None,
                   cfg=None, results_dir="results", verbose=True, robustness=None, subjects=None,
                   train_X=None, all_versions=False):
    """Run (or resume) one experiment and print its summary. Returns the summary dict.

    robustness: optional {target: channel indices}; see run_loso.
    subjects:   optional subset of test subjects (to split one run over several
                notebooks; give each part its own name and combine with merge_parts).
                Every subject gets the same seed as in a full run.
    train_X, all_versions: alternative training data (e.g. shifted windows); see run_loso.
    """
    cfg = cfg or TrainConfig()
    path = os.path.join(results_dir, f"{name}.csv")
    print(f"\n=== {name} | {transform or ('all versions of train_X' if all_versions else 'no augmentation')}"
          f"{' + ' + repr(pair_transform) if pair_transform else ''} "
          f"| started {time.strftime('%H:%M')} ===", flush=True)
    start = time.time()
    run_loso(X, y, groups, make_model, transform=transform, pair_transform=pair_transform,
             cfg=cfg, results_csv=path, verbose=verbose, robustness=robustness, subjects=subjects,
             train_X=train_X, all_versions=all_versions)
    rows = load_results(path)
    s = summarize(rows)
    loss = np.mean([float(r["final_train_loss"]) for r in rows])
    print(f">>> {name}: acc {100 * s['accuracy'][0]:.2f} ± {100 * s['accuracy'][1]:.2f} | "
          f"F1 {100 * s['macro_f1'][0]:.2f} ± {100 * s['macro_f1'][1]:.2f} | "
          f"train loss {loss:.3f} | {len(rows)} folds | {(time.time() - start) / 60:.0f} min", flush=True)
    return s


def compare_runs(results_dir, baseline, pattern="*.csv"):
    """Compare every results CSV in a folder with one baseline run (paired by subject).

    baseline: file name without '.csv', e.g. "conv1d_noaug_eda_seed0".
    Returns a pandas DataFrame sorted by accuracy.
    With many runs, use a stricter threshold for p (e.g. 0.05 / number of runs).
    """
    import pandas as pd

    def read(path):
        return pd.DataFrame(load_results(path)).astype(
            {"accuracy": float, "macro_f1": float, "final_train_loss": float}).set_index("subject")

    def ci(v):
        return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))

    ref_path = os.path.join(results_dir, baseline + ".csv")
    ref = read(ref_path)
    paths = sorted(set(glob.glob(os.path.join(results_dir, pattern))) | {ref_path})   # baseline always listed
    rows = []
    for path in paths:
        name = os.path.basename(path)[:-4]
        df = read(path)
        common = ref.index.intersection(df.index)
        d = df.loc[common, "accuracy"] - ref.loc[common, "accuracy"]
        rows.append({
            "run": name, "folds": len(df),
            "acc": 100 * df["accuracy"].mean(), "±acc": 100 * ci(df["accuracy"]),
            "f1": 100 * df["macro_f1"].mean(), "±f1": 100 * ci(df["macro_f1"]),
            "train_loss": df["final_train_loss"].mean(),
            "gain": 100 * d.mean(), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
            "p": stats.wilcoxon(d).pvalue if (d != 0).any() else np.nan,
        })
    return pd.DataFrame(rows).sort_values("acc", ascending=False).reset_index(drop=True)


def _last_layer_grad(model):
    """Gradient of the model's output layer(s), flattened (reference signal)."""
    import torch
    return torch.cat([w.grad.detach().flatten().cpu() for w in model.last_layer_weights()])


def _noisy_validation(xv, rng, corruptions, snrs):
    """Corrupt a validation batch with one randomly chosen corruption and SNR
    (validation loss on noisy data = a robustness objective)."""
    from ..corruptions import corrupt
    return corrupt(xv, str(rng.choice(corruptions)), float(rng.choice(snrs)), seed=int(rng.integers(2 ** 31)))


def autoda_gradient_snr(X, y, modalities, estimator="dada", batchnorm=True, steps=300,
                        warmup_epochs=3, batch_size=100, device=None, seed=0,
                        objective="train", groups=None, val_fraction=0.2, make_model=None,
                        val_corruptions=None, val_snrs=(10, 5, 0)):
    """Diagnose whether AutoDA's policy gradient carries a consistent signal.

    Warms up the model (default Conv-1D; make_model() for another, e.g.
    lambda: LateFusionCNN()) without augmentation, then collects the policy gradients
    over `steps` batches (without updating anything) and returns, per parameter
    group, mean(|mean gradient| / std of gradient) over its parameters.

    objective="train": gradient of the training loss (Yang et al.).
    objective="val":   gradient of the validation loss after a training step
                       (DADA, second-order approximation); needs `groups`, and
                       uses a share `val_fraction` of the subjects as validation.
    val_corruptions:   with objective="val", e.g. ("gaussian", "powerline"): every
                       validation batch is corrupted with one of these at one of
                       `val_snrs` (dB), so the objective rewards robustness
                       instead of clean accuracy.

    "noise_level" is the value expected for pure noise, sqrt(2 / (pi * steps));
    "reference_model" is the same measure for the model's own last-layer
    gradient, which does carry a signal (shows that the measure can detect one).
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from ..augmenter import Augmenter
    from ..models import Conv1D
    from .autoda import AutoDA, validation_hypergradient
    from .dataset import SignalDataset
    from .loso import TrainConfig, train_model

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    train_idx, val_idx = np.arange(len(X)), None
    if objective == "val":
        if groups is None:
            raise ValueError("objective='val' needs groups (subject IDs)")
        subjects = rng.permutation(np.unique(groups))
        n_val = max(1, int(round(val_fraction * len(subjects))))
        val_idx = np.flatnonzero(np.isin(groups, subjects[:n_val]))
        train_idx = np.flatnonzero(~np.isin(groups, subjects[:n_val]))
    elif objective != "train":
        raise ValueError("objective must be 'train' or 'val'")
    if val_corruptions and objective != "val":
        raise ValueError("val_corruptions needs objective='val'")

    torch.manual_seed(seed)
    model = (make_model() if make_model else Conv1D(in_channels=X.shape[1], batchnorm=batchnorm)).to(device)
    train_model(model, DataLoader(SignalDataset(X[train_idx], y[train_idx]), batch_size=batch_size,
                                  shuffle=True), TrainConfig(epochs=warmup_epochs, device=device), device)
    model.train()
    auto = AutoDA(Augmenter(modalities, seed=seed), seed=seed, estimator=estimator).to(device)
    names = ["weights", "probabilities", "magnitudes"]
    grads = {n: [] for n in names + ["reference_model"]}
    for _ in range(steps):
        idx = rng.choice(train_idx, batch_size, replace=False)
        k, mask, p_st, w_st = auto.sample()
        x0 = torch.as_tensor(X[idx], dtype=torch.float32, device=device)
        xa = torch.as_tensor(auto.augment(X[idx], k, mask), dtype=torch.float32, device=device)
        yt = torch.as_tensor(y[idx], device=device)
        x_in = auto(xa, k, mask, p_st, w_st, x_orig=x0)
        if objective == "train":
            loss = model_loss(model, x_in, yt)
            auto.zero_grad(); model.zero_grad(); loss.backward()
            policy = [p.grad if p.grad is not None else torch.zeros_like(p) for p in auto.parameters()]
        else:
            vi = rng.choice(val_idx, batch_size, replace=False)
            xv = _noisy_validation(X[vi], rng, val_corruptions, val_snrs) if val_corruptions else X[vi]
            xv = torch.as_tensor(xv, dtype=torch.float32, device=device)
            yv = torch.as_tensor(y[vi], device=device)
            policy = validation_hypergradient(model, auto, x_in, yt, xv, yv)
            model.zero_grad()
            model_loss(model, xa, yt).backward()
        for n, g in zip(names, policy):
            grads[n].append(g.detach().flatten().cpu())
        grads["reference_model"].append(_last_layer_grad(model))
    result = {}
    for name, gs in grads.items():
        gs = torch.stack(gs)
        result[name] = float((gs.mean(0).abs() / (gs.std(0) + 1e-12)).mean())
    result["noise_level"] = float(np.sqrt(2 / (np.pi * steps)))
    return result


def compare_robustness(results_dir, names, reference, target="all"):
    """Robustness to test-time corruptions, following Hendrycks & Dietterich (2019).

    names:     run names (without '.csv') that were trained with robustness=...
    reference: the run all others are compared with (e.g. no augmentation)
    target:    which corrupted channels to report ("all", "eda", ...)

    Errors are E = 1 - accuracy, averaged over subjects. Per corruption c:
        CE_c          = sum_s E_{s,c} / sum_s E^ref_{s,c}
        Relative CE_c = sum_s (E_{s,c} - E_clean) / sum_s (E^ref_{s,c} - E^ref_clean)
    mCE and relative mCE are their means over corruptions (reference = 100 %).
    "drop" is clean accuracy minus corrupted accuracy (averaged over all
    corruptions and SNRs), compared with the reference by a Wilcoxon test
    paired by subject.

    Returns (summary, detail): one row per run, and accuracy per run,
    corruption and SNR.
    """
    import pandas as pd

    clean, robust = {}, {}
    for n in names:
        clean[n] = pd.DataFrame(load_results(os.path.join(results_dir, n + ".csv"))).astype(
            {"accuracy": float}).set_index("subject")["accuracy"]
        r = pd.read_csv(os.path.join(results_dir, n + "_robust.csv"), dtype={"subject": str})
        robust[n] = r[r.target == target].drop_duplicates(["subject", "corruption", "snr"])
    subjects = sorted(set.intersection(*(set(clean[n].index) & set(robust[n].subject) for n in names)))
    detail = pd.concat(
        [robust[n][robust[n].subject.isin(subjects)].assign(run=n) for n in names]
    ).groupby(["run", "corruption", "snr"], as_index=False)["accuracy"].mean()

    def per_subject_drop(n):
        r = robust[n][robust[n].subject.isin(subjects)].groupby("subject")["accuracy"].mean()
        return clean[n].loc[subjects] - r.loc[subjects]

    corruptions = sorted(detail.corruption.unique())
    err = {n: 1 - detail[detail.run == n].set_index(["corruption", "snr"])["accuracy"] for n in names}
    err_clean = {n: 1 - clean[n].loc[subjects].mean() for n in names}
    ref_drop = per_subject_drop(reference)
    rows = []
    for n in names:
        ce, rel = [], []
        for c in corruptions:
            e, e_ref = err[n].loc[c], err[reference].loc[c]
            ce.append(e.sum() / e_ref.sum())
            denom = (e_ref - err_clean[reference]).sum()
            rel.append((e - err_clean[n]).sum() / denom if denom > 0 else np.nan)
        drop = per_subject_drop(n)
        p = stats.wilcoxon(drop, ref_drop).pvalue if n != reference and (drop != ref_drop).any() else np.nan
        rows.append({"run": n, "clean": 100 * (1 - err_clean[n]),
                     "corrupted": 100 * detail[detail.run == n]["accuracy"].mean(),
                     "drop": 100 * drop.mean(), "mCE": 100 * np.mean(ce),
                     "rel_mCE": 100 * np.nanmean(rel),
                     **{f"relCE_{c}": 100 * v for c, v in zip(corruptions, rel)},
                     "p_drop": p, "subjects": len(subjects)})
    detail["accuracy"] *= 100
    return pd.DataFrame(rows), detail


def split_subjects(groups, n_parts):
    """Split the subjects (in LOSO order) into n_parts consecutive, nearly equal parts."""
    return [list(part) for part in np.array_split(np.unique(groups), n_parts)]


def merge_parts(results_dir, name, n_parts):
    """Combine <name>_part<k>of<n> files (results, _robust and AutoDA _policy) into <name>.

    Returns the number of subjects in the merged results file.
    """
    import csv
    parts = [f"{name}_part{k + 1}of{n_parts}" for k in range(n_parts)]
    for suffix in ("", "_robust"):
        rows, header = [], None
        for part in parts:
            path = os.path.join(results_dir, part + suffix + ".csv")
            if os.path.exists(path):
                with open(path, newline="") as f:
                    reader = csv.DictReader(f)
                    header = header or reader.fieldnames
                    rows += list(reader)
        if header:
            seen, unique = set(), []
            for r in rows:
                key = tuple(r[h] for h in header if h not in ("seconds", "final_train_loss"))
                if key not in seen:
                    seen.add(key)
                    unique.append(r)
            with open(os.path.join(results_dir, name + suffix + ".csv"), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=header)
                writer.writeheader()
                writer.writerows(unique)
    policies = [os.path.join(results_dir, part + "_policy.jsonl") for part in parts]
    if any(os.path.exists(p) for p in policies):
        with open(os.path.join(results_dir, name + "_policy.jsonl"), "w") as out:
            for p in policies:
                if os.path.exists(p):
                    with open(p) as f:
                        out.write(f.read())
    return len(load_results(os.path.join(results_dir, name + ".csv")))


def robustness_drops(results_dir, name, target="all"):
    """Per-subject drop (clean accuracy minus mean corrupted accuracy, in
    percentage points) of one run, as a pandas Series indexed by subject."""
    import pandas as pd
    clean = pd.DataFrame(load_results(os.path.join(results_dir, name + ".csv"))).astype(
        {"accuracy": float}).set_index("subject")["accuracy"]
    r = pd.read_csv(os.path.join(results_dir, name + "_robust.csv"), dtype={"subject": str})
    corrupted = r[r.target == target].groupby("subject")["accuracy"].mean()
    common = clean.index.intersection(corrupted.index)
    return 100 * (clean.loc[common] - corrupted.loc[common])


