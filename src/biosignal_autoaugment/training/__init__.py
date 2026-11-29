"""Training and evaluation: datasets, augmentation strategies, LOSO loop, experiments."""

from .autoda import AutoDA
from .dataset import SignalDataset
from .experiments import (autoda_gradient_snr, compare_robustness, compare_runs, merge_parts, robustness_drops,
                          run_experiment, split_subjects)
from .loso import TrainConfig, load_results, predict, run_loso, train_model
from .metrics import accuracy, macro_f1, summarize
from .policies import (AugMaxLite, Consistency, PairOp, RandAugment, SingleOp, TrivialAugment, WorstOfK)

__all__ = ["SignalDataset", "TrainConfig", "run_loso", "train_model", "predict", "load_results",
           "accuracy", "macro_f1", "summarize",
           "SingleOp", "PairOp", "RandAugment", "TrivialAugment", "WorstOfK", "AugMaxLite", "Consistency", "AutoDA",
           "run_experiment", "compare_runs", "compare_robustness", "merge_parts", "split_subjects",
           "robustness_drops", "autoda_gradient_snr"]
