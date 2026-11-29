"""Late-fusion CNN from Thiam et al. (2019), Sensors 19(20):4503, Fig. 4b.

One 1D CNN per modality (Table 1) produces its own softmax class
probabilities; a trainable, non-negative weight per modality (summing to one)
combines them into the final prediction (Eq. 3, decision-level fusion).
The paper fuses EDA, EMG and ECG; any two of them can be fused the same way
(e.g. EDA + ECG), with the same loss weights per branch.

Branches (7 blocks of conv -> batch norm -> max pool 2, ELU, "same" padding,
filters 16, 16, 32, 32, 64, 64, 128):
  EDA:      kernel 3, no dropout in the convolutional part
  EMG, ECG: kernel 11, dropout after every block and after flattening
Each branch ends with FC 1024 -> dropout -> FC 512 -> dropout -> FC n_classes.

Training uses the paper's weighted loss (Eq. 5):
  L = 0.2 L_eda + 0.2 L_emg + 0.2 L_ecg + 0.4 L_agg   (cross entropy each)
via model.loss(x, y), which train_model picks up automatically.

Input:  (batch, channels, time), channels in the order given by `modalities`
        (default "eda", "ecg", "emg", the order of load_biovid)
batchnorm=False removes batch normalisation (used to diagnose AutoDA).
Output: (batch, n_classes) log of the fused probabilities. They act as logits:
        argmax gives the prediction and cross entropy on them is the
        aggregation loss, so the rest of the pipeline is unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

FILTERS = (16, 16, 32, 32, 64, 64, 128)
BRANCHES = ("eda", "emg", "ecg")                    # order of the fusion weights
KERNELS = {"eda": 3, "emg": 11, "ecg": 11}
LOSS_WEIGHTS = {"eda": 0.2, "emg": 0.2, "ecg": 0.2, "agg": 0.4}
ALIASES = {"gsr": "eda"}


class _Branch(nn.Module):
    def __init__(self, kernel, block_dropout, length=1152, n_classes=2, dropout=0.25, batchnorm=True):
        super().__init__()
        layers, c_in = [], 1
        for c_out in FILTERS:
            layers += [nn.Conv1d(c_in, c_out, kernel, padding="same"), nn.ELU(),
                       nn.BatchNorm1d(c_out) if batchnorm else nn.Identity(), nn.MaxPool1d(2)]
            if block_dropout:
                layers.append(nn.Dropout(dropout))
            c_in, length = c_out, length // 2
        layers.append(nn.Flatten())
        if block_dropout:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(c_in * length, 1024), nn.ELU(), nn.Dropout(dropout),
                   nn.Linear(1024, 512), nn.ELU(), nn.Dropout(dropout),
                   nn.Linear(512, n_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                           # (batch, 1, time) -> logits
        return self.net(x)


class LateFusionCNN(nn.Module):
    def __init__(self, n_classes=2, length=1152, modalities=("eda", "ecg", "emg"), dropout=0.25,
                 loss_weights=None, batchnorm=True):
        super().__init__()
        names = [ALIASES.get(m.lower(), m.lower()) for m in modalities]
        if len(names) < 2 or len(set(names)) != len(names) or not set(names) <= set(BRANCHES):
            raise ValueError(f"late fusion needs two or three different signals of EDA/GSR, ECG, EMG, got {modalities}")
        self.names = [name for name in BRANCHES if name in names]       # fusion order
        self.channel = {name: names.index(name) for name in self.names}
        self.branches = nn.ModuleDict({
            name: _Branch(KERNELS[name], block_dropout=name != "eda", length=length,
                          n_classes=n_classes, dropout=dropout, batchnorm=batchnorm)
            for name in self.names})
        # Unconstrained scores; softmax keeps the weights positive and summing to one.
        # Zeros = equal weights at the start.
        self.fusion_scores = nn.Parameter(torch.zeros(len(self.names)))
        self.loss_weights = dict(loss_weights or LOSS_WEIGHTS)

    def fusion_weights(self):
        """Current modality weights (alpha_eda, alpha_emg, alpha_ecg) as a dict."""
        alpha = torch.softmax(self.fusion_scores.detach(), 0).cpu().tolist()
        return dict(zip(self.names, alpha))

    def branch_logits(self, x):
        return {name: branch(x[:, self.channel[name]:self.channel[name] + 1])
                for name, branch in self.branches.items()}

    def _fuse(self, logits):
        alpha = torch.softmax(self.fusion_scores, 0)
        probs = sum(a * F.softmax(logits[name], dim=1) for a, name in zip(alpha, self.names))
        return torch.log(probs.clamp_min(1e-12))

    def forward(self, x):
        return self._fuse(self.branch_logits(x))

    def loss(self, x, y):
        """Weighted sum of the three branch losses and the fused loss (Eq. 5).
        y may be class indices or class probabilities (mixup / ModMix)."""
        logits = self.branch_logits(x)
        total = self.loss_weights["agg"] * F.cross_entropy(self._fuse(logits), y)
        for name in self.names:
            total = total + self.loss_weights[name] * F.cross_entropy(logits[name], y)
        return total

    def last_layer_weights(self):
        """Output-layer weights of all branches (reference gradient in the AutoDA diagnosis)."""
        return [self.branches[name].net[-1].weight for name in self.names]
