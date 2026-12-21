"""SenseEmotion augmentation runs of one seed (notebook section 8b), as a separate process.

Several seeds can then share one GPU: the network is small and one run leaves most of the
GPU idle. Finished subjects are skipped, so a run continues where it stopped.

Usage:
    python scripts/run_senseemotion_seed.py --seed 1 --workers 3 \
        --data /content/drive/MyDrive/SenseEmotion/senseemotion_test.npz \
        --results /content/drive/MyDrive/senseemotion_results
"""

import argparse

import numpy as np

from biosignal_autoaugment import Augmenter
from biosignal_autoaugment.data import load_biovid
from biosignal_autoaugment.models import LateFusionCNN
import biosignal_autoaugment.training as T

PREFIX, SUFFIX = "senseemotion_latefusion_all", "thiamlr_fusionlr1e-3"
STRATEGIES = ("noaug", "ta_chain3", "maxup_k4_chain3", "augmax_k4_chain3")


def make_transform(strategy):
    ta = lambda: T.TrivialAugment(Augmenter(["eda", "ecg", "emg"], seed=0), n_ops=3)
    return {"noaug": lambda: None,
            "ta_chain3": ta,
            "maxup_k4_chain3": lambda: T.WorstOfK(ta(), k=4),
            "augmax_k4_chain3": lambda: T.AugMaxLite(ta(), k=4, steps=3, step_size=0.5)}[strategy]()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=3, help="augmentation processes of this run")
    p.add_argument("--data", required=True, help="senseemotion_test.npz from build_senseemotion")
    p.add_argument("--results", required=True)
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-5, help="learning rate of the branches")
    p.add_argument("--suffix", default=SUFFIX, help="end of the run name, e.g. hpo_lr3e-5")
    p.add_argument("--n-subjects", type=int, default=None,
                   help="test only this many subjects, drawn at random (always the same ones)")
    a = p.parse_args()

    X, y, g = load_biovid(a.data, classes=(0, 3))
    subjects = None
    if a.n_subjects:
        subjects = sorted(np.random.default_rng(0).choice(np.unique(g), a.n_subjects, replace=False))
        print("test subjects:", [str(s) for s in subjects], flush=True)
    for strategy in a.strategies:
        cfg = T.TrainConfig(lr=a.lr, lr_decay=1.0, epochs=a.epochs, batch_size=100, seed=a.seed,
                            num_workers=a.workers, fusion_lr=1e-3)
        T.run_experiment(f"{PREFIX}_{strategy}_{a.suffix}_seed{a.seed}", X, y, g,
                         lambda: LateFusionCNN(n_classes=2, length=X.shape[2]),
                         transform=make_transform(strategy), cfg=cfg, results_dir=a.results, verbose=True,
                         robustness={"all": [0, 1, 2], "eda": [0]}, subjects=subjects)


if __name__ == "__main__":
    main()
