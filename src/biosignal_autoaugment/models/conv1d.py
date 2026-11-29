"""Conv-1D backbone from Yang et al. (2022), Table 6.

Four convolution blocks (32 -> 64 -> 128 -> 256 filters, kernel 5), each with
batch norm and ReLU; the first three end with max pooling (factor 3). Global
average pooling and one linear layer give the class scores.

Input:  (batch, channels, time), e.g. (100, 3, 1152)
Output: (batch, n_classes) logits

dropout > 0 adds dropout before the linear layer (regularised baseline).
batchnorm=False removes batch normalisation (used to diagnose AutoDA).
"""

import torch.nn as nn


def _block(c_in, c_out, pool, batchnorm=True):
    layers = [nn.Conv1d(c_in, c_out, kernel_size=5, padding=2),
              nn.BatchNorm1d(c_out) if batchnorm else nn.Identity(), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool1d(3))
    return layers


class Conv1D(nn.Module):
    def __init__(self, in_channels=3, n_classes=2, dropout=0.0, batchnorm=True):
        super().__init__()
        bn = batchnorm
        self.features = nn.Sequential(
            *_block(in_channels, 32, pool=True, batchnorm=bn),    # time 1152 -> 384
            *_block(32, 64, pool=True, batchnorm=bn),             # 384 -> 128
            *_block(64, 128, pool=True, batchnorm=bn),            # 128 -> 42
            *_block(128, 256, pool=False, batchnorm=bn),
            nn.AdaptiveAvgPool1d(1),                # -> (batch, 256, 1)
        )
        self.dropout = nn.Dropout(dropout)          # 0.0 = off (Yang et al. setting)
        self.classifier = nn.Linear(256, n_classes)

    def forward(self, x):
        return self.classifier(self.dropout(self.features(x).flatten(1)))

    def last_layer_weights(self):
        """Weights of the output layer (reference gradient in the AutoDA diagnosis)."""
        return [self.classifier.weight]
