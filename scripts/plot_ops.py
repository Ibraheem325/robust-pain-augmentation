"""Plot every single-sample operation on one EDA/ECG/EMG window.

Usage:
    python scripts/plot_ops.py                          # synthetic sample, magnitude 0.5
    python scripts/plot_ops.py --magnitude 1.0
    python scripts/plot_ops.py --npz partA_clean.npz --index 0   # a real BioVid sample
Saves ops_overview.png in the current folder.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from biosignal_autoaugment import Augmenter
from biosignal_autoaugment.data import FS, load_biovid
from biosignal_autoaugment.synthetic import make_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--magnitude", type=float, default=0.5)
    parser.add_argument("--out", default="ops_overview.png")
    parser.add_argument("--npz", help="path to partA_clean.npz (default: synthetic sample)")
    parser.add_argument("--index", type=int, default=0, help="which real sample to plot")
    args = parser.parse_args()

    if args.npz:
        X, y, groups = load_biovid(args.npz, classes=(0, 4))
        x, modalities, fs = X[args.index].astype(float), ["eda", "ecg", "emg"], FS
        print(f"Sample {args.index}: subject {groups[args.index]}, "
              f"label {'PA4' if y[args.index] else 'BL1'}")
    else:
        fs = 256
        x, modalities = make_sample(fs=fs, seed=0)
    t = np.arange(x.shape[1]) / fs
    multimodal = Augmenter(modalities, seed=0)
    emg_only = Augmenter(["emg"], seed=0)
    names = list(dict.fromkeys(multimodal.list_ops("single") + emg_only.list_ops("single")))

    fig, axes = plt.subplots(len(names), 3, figsize=(13, 1.6 * len(names)), sharex=True)
    for row, name in enumerate(names):
        if multimodal.is_available(name):
            out = multimodal.apply(x, name, args.magnitude)
        else:  # e.g. permutation: only allowed on EMG
            out = x.copy()
            out[2] = emg_only.apply(x[2:3], name, args.magnitude)[0]
        for col, label in enumerate(["EDA", "ECG", "EMG"]):
            ax = axes[row, col]
            ax.plot(t, x[col], color="0.7", lw=0.8, label="original")
            ax.plot(t, out[col], color="tab:red", lw=0.8, label="augmented")
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center")
    axes[0, 0].legend(loc="upper left", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(f"All operations at magnitude {args.magnitude}")
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
