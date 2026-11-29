# Hardness-Aware Data Augmentation for Robust Pain Recognition from Physiological Signals

Code for the paper of the same title. It compares data augmentation strategies for pain recognition from
electrodermal activity (EDA), the electrocardiogram (ECG) and the electromyogram (EMG) on the BioVid Heat
Pain Database, by their accuracy and by their robustness to synthetic noise and artefacts.

- **Strategies:** no augmentation, augmentations from prior work (window shifting, mixup, ModMix, CutMix and a
  learned policy), single operations chosen by hand, random policies (RandAugment and TrivialAugment) and three
  hardness-aware strategies adapted from computer vision (MaxUp-Bio, AugMax-Bio and AugMix-JSD-Bio).
- **Network and protocol:** the late-fusion network of Thiam et al. (2021), leave-one-subject-out
  cross-validation over the 87 participants, three seeds.
- **Robustness:** four corruptions (baseline wander, power-line interference, motion artefacts, Gaussian noise)
  at five signal-to-noise ratios, measured by the drop in accuracy and the relative mean corruption error.

## Repository structure

```
src/biosignal_autoaugment/
    ops/            the augmentation operations (magnitude, time and pairwise operations)
    config.py       the operations and their strengths
    augmenter.py    applies an operation by name and strength to a window of the three signals
    corruptions.py  the four corruptions used for testing
    data/           loading of BioVid Part A and per-subject normalisation
    models/         the late-fusion network
    training/       the strategies, the training loop with LOSO and the learned policy (AutoDA)
    analysis.py     the tables of the paper from the saved results
notebooks/
    run_experiments.ipynb   all experiments and tables (Google Colab)
scripts/
    plot_ops.py     plots every operation on one window
tests/              unit tests
```

The strategies of the paper correspond to these classes in `training/policies.py`:

| Paper | Class |
|---|---|
| single operation | `SingleOp` |
| mixup, ModMix, CutMix | `PairOp` |
| RandAugment, TrivialAugment | `RandAugment`, `TrivialAugment` |
| MaxUp-Bio | `WorstOfK` |
| AugMax-Bio | `AugMaxLite` |
| AugMix-JSD-Bio | `Consistency` |
| learned policy | `AutoDA` (`training/autoda.py`) |

## Installation

```bash
git clone <this repository>
cd <repository>
pip install -e ".[dev]"
pytest
```

Python 3.10 or newer. The experiments need a GPU; we ran them on Google Colab (NVIDIA L4 and T4).

## Data

The BioVid Heat Pain Database cannot be redistributed. It is available for research on request from its
authors. We used Part A as provided, with two folders per signal (GSR = EDA, ECG, EMG):

- `Test`: every window once, unshifted, 100 windows per participant (20 per pain level),
- `Train`: every window in nine versions shifted by -1 s to +1 s in steps of 250 ms, used only for window
  shifting.

The notebook collects the `Test` folder into one file with `data.build_partA`, holding

- `X`: (8700, 3, 1152), EDA, ECG and EMG of the trapezius, windows of 4.5 s at 256 Hz,
- `y`: (8700,), 0 = no pain (T0), 1 to 4 = pain levels T1 to T4,
- `subject`: (8700,), the participant of each window.

## Reproducing the results

Open `notebooks/run_experiments.ipynb` in Google Colab, set the paths to the data and the results folder,
and run the cells. The notebook

1. defines every strategy of the paper with its settings,
2. runs a strategy with `run(name, seed, task)`, where `task` is `'binary'` (no pain against the highest pain
   level) or `'five'` (all five levels); every finished subject is saved at once, so a run continues where it
   stopped after a disconnect,
3. computes the learned-policy diagnostic of Section 4.1,
4. builds Tables 2 to 8 from the saved results with `analysis.table`.

## Citation

Will be added after publication.

## License

MIT, see `LICENSE`. The license covers the code only, not the BioVid data.
