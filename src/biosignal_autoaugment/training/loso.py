"""Leave-one-subject-out training and evaluation.

Training follows Yang et al. (2022): Adam, learning rate 1e-3 decayed by 0.9
every 5 epochs, batch size 100, 50 epochs, and the model after the final
epoch is evaluated (no early stopping, so no validation split is needed).

Results are appended to a CSV after every fold. If the run is interrupted
(e.g. a Colab disconnect), calling run_loso again with the same CSV skips the
subjects that are already done.

Speed: with num_workers > 0, samples are augmented in parallel CPU processes.
Each worker gets its own random seed (derived from the fold seed), so workers
never repeat each other's augmentations and runs stay reproducible.
"""

import csv
import json
import os
import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, get_worker_info

from .dataset import SignalDataset
from .metrics import accuracy, macro_f1

FIELDS = ["subject", "accuracy", "macro_f1", "n_test", "final_train_loss", "seconds"]
ROBUST_FIELDS = ["subject", "target", "corruption", "snr", "accuracy", "macro_f1"]


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 100
    lr: float = 1e-3
    lr_decay: float = 0.9
    decay_every: int = 5
    weight_decay: float = 0.0     # L2 penalty in Adam; 0.0 = Yang et al. setting
    fusion_lr: float = None       # learning rate of late-fusion weights (fusion_scores); None = lr
    seed: int = 0
    num_workers: int = 0          # parallel augmentation processes, e.g. os.cpu_count() - 2
    deterministic: bool = False   # True = bit-exact GPU results, slightly slower
    device: str = None            # None = GPU if available, else CPU


def _seed_worker(worker_id):
    """Give each data-loader worker its own seed for numpy and the policy."""
    seed = torch.initial_seed() % 2 ** 32        # differs per worker, fixed by the loader's generator
    np.random.seed(seed)
    transform = get_worker_info().dataset.transform
    if hasattr(transform, "reseed"):
        transform.reseed(seed)


def model_loss(model, x, y):
    """Training loss of a model: its own loss() if it has one (LateFusionCNN:
    branch + fused losses), otherwise cross entropy on its output."""
    return model.loss(x, y) if hasattr(model, "loss") else nn.functional.cross_entropy(model(x), y)


def train_model(model, loader, cfg, device, pair_transform=None, auto=None, selector=None, lossfn=None):
    """Train in place; returns the average training loss of each epoch.

    pair_transform: optional batch-level policy (mixup / ModMix) that returns
                    soft targets; the loss then uses class probabilities.
    auto:           optional learnable batch-level policy (AutoDA); its
                    parameters are optimised jointly with the model.
    selector:       optional policy with select(model, xb, yb, device) that picks one
                    of several augmented candidates per sample (WorstOfK).
    lossfn:         optional policy with compute_loss(model, xb, yb, device) that
                    replaces the training loss (Consistency, AugMaxLite).
    """
    fusion = [model.fusion_scores] if cfg.fusion_lr is not None and hasattr(model, "fusion_scores") else []
    params = [p for p in model.parameters() if all(p is not f for f in fusion)]
    params += list(auto.parameters()) if auto is not None else []
    groups = [{"params": params}] + ([{"params": fusion, "lr": cfg.fusion_lr}] if fusion else [])
    optimizer = torch.optim.Adam(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.decay_every, gamma=cfg.lr_decay)
    history = []
    for _ in range(cfg.epochs):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            if pair_transform is not None:
                xb, yb = pair_transform(xb.numpy(), yb.numpy())
                xb = torch.as_tensor(xb, dtype=torch.float32)
                yb = torch.as_tensor(yb, dtype=torch.float32)
            if auto is not None:
                k, mask, p_st, w_st = auto.sample()
                x_orig = xb.to(device)
                x_aug = torch.as_tensor(auto.augment(xb.numpy(), k, mask), dtype=torch.float32).to(device)
                xb = auto(x_aug, k, mask, p_st, w_st, x_orig=x_orig)
            if selector is not None:
                xb = selector.select(model, xb, yb, device)
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = lossfn.compute_loss(model, xb, yb, device) if lossfn is not None else model_loss(model, xb, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
            n += len(yb)
        scheduler.step()
        history.append(total / n)
        if auto is not None:
            auto.end_epoch()
    return history


@torch.no_grad()
def predict(model, X, device, batch_size=500):
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        preds.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def _done_subjects(path):
    if not path or not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {row["subject"] for row in csv.DictReader(f)}


def _logged_subjects(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)["subject"] for line in f if line.strip()}


def _append_row(path, row):
    """Append one fold, unless that subject is already in the file
    (protects against duplicates when a run is restarted or runs twice)."""
    if str(row["subject"]) in _done_subjects(path):     # the CSV stores subject IDs as text
        warnings.warn(f"{row['subject']} already in {os.path.basename(path)}; not written again")
        return False
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return True


@torch.no_grad()
def branch_accuracies(model, X, y, device, batch_size=500):
    """Test accuracy of each branch of a late-fusion model on its own."""
    model.eval()
    preds = {}
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32).to(device)
        for name, logits in model.branch_logits(xb).items():
            preds.setdefault(name, []).append(logits.argmax(1).cpu().numpy())
    return {name: accuracy(y, np.concatenate(p)) for name, p in preds.items()}


def robustness_rows(model, X_test, y_test, device, targets, subject_index,
                    corruptions=None, snrs=None):
    """Accuracy and F1 of a trained model on corrupted copies of the test data.

    targets: {name: channel indices}, e.g. {"all": [0, 1, 2], "eda": [0]}.
    The noise depends only on (subject, target, corruption, SNR), so every
    model is tested on the same corrupted windows.
    """
    from ..corruptions import CORRUPTIONS, SNRS, corrupt
    corruptions = corruptions or CORRUPTIONS
    snrs = snrs or SNRS
    rows = []
    for t, (target, channels) in enumerate(targets.items()):
        for c, name in enumerate(corruptions):
            for s, snr in enumerate(snrs):
                Xc = corrupt(X_test, name, snr, channels=channels, seed=[subject_index, t, c, s])
                pred = predict(model, Xc, device)
                rows.append({"target": target, "corruption": name, "snr": snr,
                             "accuracy": accuracy(y_test, pred), "macro_f1": macro_f1(y_test, pred)})
    return rows


def _append_robust(path, subject, rows):
    """Append the corrupted-test rows of one fold, unless the subject is already in the file."""
    if str(subject) in _done_subjects(path):
        return
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROBUST_FIELDS)
        if new_file:
            writer.writeheader()
        for r in rows:
            writer.writerow({"subject": subject, **r})


def run_loso(X, y, groups, make_model, transform=None, cfg=None, results_csv=None,
             subjects=None, verbose=True, pair_transform=None, robustness=None,
             train_X=None, all_versions=False):
    """Train and test one model per left-out subject.

    make_model:     function returning a fresh, untrained model, e.g. lambda: Conv1D()
    transform:      augmentation policy for training (None = baseline); per-sample
                    policies run in the data loader, learnable batch-level
                    policies (AutoDA) in the training loop. For AutoDA, the
                    learned policy of every fold is saved to <results>_policy.jsonl
    pair_transform: batch-level pairwise policy, e.g. PairOp(aug, "mixup", 0.25)
    results_csv:    file to append one row per fold to (enables resuming)
    subjects:       optional subset of subjects to run, e.g. the first 3 to time a fold
    robustness:     optional {target: channel indices}, e.g. {"all": [0, 1, 2], "eda": [0]}.
                    Each fold's model is also tested on corrupted copies of the test
                    subject (see corruptions.py); rows go to <results>_robust.csv
                    For late-fusion models, the learned fusion weights and the test
                    accuracy of each branch go to <results>_fusion.jsonl.
    train_X:        optional training data aligned with X, e.g. the shifted windows of
                    load_biovid_shifted (N, versions, channels, time); the test data
                    always come from X. With all_versions=True the model trains on every
                    version (the training set grows by the number of versions); this
                    is how window shifting is run.

    Returns the list of result rows (dicts) for the folds run in this call.
    """
    cfg = cfg or TrainConfig()
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.deterministic:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    all_subjects = list(np.unique(groups))
    todo = list(subjects) if subjects is not None else all_subjects
    done = _done_subjects(results_csv)
    if results_csv:
        os.makedirs(os.path.dirname(os.path.abspath(results_csv)), exist_ok=True)

    auto = transform if getattr(transform, "batch_level", False) else None
    sample_transform = None if auto is not None else transform
    selector = transform if getattr(transform, "selects", False) else None
    lossfn = transform if getattr(transform, "custom_loss", False) else None
    if auto is not None:
        auto.to(device)
    policy_log = results_csv[:-4] + "_policy.jsonl" if (auto is not None and results_csv) else None
    if policy_log is None and hasattr(transform, "policy_state") and results_csv:
        policy_log = results_csv[:-4] + "_policy.jsonl"          # learned policies other than AutoDA

    rows = []
    for subject in todo:
        if str(subject) in done:                          # done holds IDs as text (from the CSV)
            continue
        start = time.time()
        fold_seed = cfg.seed + all_subjects.index(subject)   # same seed per subject on every run
        torch.manual_seed(fold_seed)
        np.random.seed(fold_seed)
        for policy in (transform, pair_transform):
            if hasattr(policy, "reseed"):
                policy.reseed(fold_seed)

        train_idx = np.flatnonzero(groups != subject)
        test_idx = np.flatnonzero(groups == subject)
        workers = cfg.num_workers
        x_train, y_train = (X if train_X is None else train_X)[train_idx], y[train_idx]
        if all_versions:
            n_versions = x_train.shape[1]
            x_train = x_train.reshape(-1, *x_train.shape[2:])
            y_train = np.repeat(y_train, n_versions)
        loader = DataLoader(SignalDataset(x_train, y_train, sample_transform),
                            batch_size=cfg.batch_size, shuffle=True, num_workers=workers,
                            worker_init_fn=_seed_worker if workers else None,
                            persistent_workers=workers > 0, pin_memory=device == "cuda",
                            generator=torch.Generator().manual_seed(fold_seed))

        model = make_model().to(device)
        history = train_model(model, loader, cfg, device, pair_transform, auto, selector, lossfn)
        pred = predict(model, X[test_idx], device)
        if selector is not None and hasattr(selector, "probe") and results_csv:
            choices_log = results_csv[:-4] + "_choices.jsonl"
            if str(subject) not in _logged_subjects(choices_log):
                rec = selector.probe(model, X[train_idx], y[train_idx], device, seed=fold_seed)
                with open(choices_log, "a") as f:
                    f.write(json.dumps({"subject": str(subject), **rec}) + "\n")
        if hasattr(model, "fusion_weights") and results_csv:
            fusion_log = results_csv[:-4] + "_fusion.jsonl"
            if str(subject) not in _logged_subjects(fusion_log):
                rec = {"subject": str(subject), "weights": model.fusion_weights(),
                       "branch_accuracy": branch_accuracies(model, X[test_idx], y[test_idx], device)}
                with open(fusion_log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if robustness:
            robust = robustness_rows(model, X[test_idx], y[test_idx], device, robustness,
                                     all_subjects.index(subject))
            if results_csv:     # written before the main row, so a resumed run never misses them
                _append_robust(results_csv[:-4] + "_robust.csv", subject, robust)

        row = {"subject": subject,
               "accuracy": accuracy(y[test_idx], pred),
               "macro_f1": macro_f1(y[test_idx], pred),
               "n_test": len(test_idx),
               "final_train_loss": history[-1],
               "seconds": round(time.time() - start, 1)}
        if results_csv and not _append_row(results_csv, row):
            continue
        if policy_log:
            with open(policy_log, "a") as f:
                state = ({"policy": auto.learned_policy(), "history": auto.history} if auto is not None
                         else transform.policy_state())
                f.write(json.dumps({"subject": str(subject), **state}) + "\n")
        rows.append(row)
        if verbose:
            print(f"[{len(done) + len(rows)}/{len(all_subjects)}] {subject}: "
                  f"acc={row['accuracy']:.3f} f1={row['macro_f1']:.3f} "
                  f"loss={row['final_train_loss']:.3f} ({row['seconds']} s)", flush=True)
    return rows


def load_results(path):
    """Read a results CSV back as a list of dicts (for summarize()).

    Duplicate subjects (e.g. from an interrupted run) are dropped, keeping the first.
    """
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    seen, unique = set(), []
    for r in rows:
        if r["subject"] not in seen:
            seen.add(r["subject"])
            unique.append(r)
    if len(unique) < len(rows):
        warnings.warn(f"{os.path.basename(path)}: {len(rows) - len(unique)} duplicate row(s) ignored")
    return unique
