"""Neural network models for 1D physiological signals."""

from .conv1d import Conv1D
from .late_fusion import LateFusionCNN

__all__ = ["Conv1D", "LateFusionCNN"]
