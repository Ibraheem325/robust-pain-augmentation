"""Augmentation operations for physiological signals (EDA, ECG, EMG).

Basis for automated augmentation (AutoAugment / RandAugment / TrivialAugment).
"""

from .augmenter import Augmenter
from .config import MODALITIES, OPS, OpSpec

__all__ = ["Augmenter", "OPS", "OpSpec", "MODALITIES"]
