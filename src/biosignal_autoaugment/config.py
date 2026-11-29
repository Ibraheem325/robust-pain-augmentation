"""The augmentation pool: one entry per operation.

Each OpSpec says
  - which function implements it,
  - how the shared magnitude (0-1) maps to its parameter: value = low + m*(high-low),
  - which modalities it is allowed on (the per-modality allow-list),
  - whether it must be applied to all channels together (synced time operations).

Ranges follow the biobehavioral paper (Yang et al., 2022, Table 4 and code) so
results stay comparable. Magnitude 0 always means "no change".
"""

from dataclasses import dataclass
from typing import Callable

from .ops import magnitude, pairwise, time

MODALITIES = ("eda", "ecg", "emg")
ALL = frozenset(MODALITIES)


@dataclass(frozen=True)
class OpSpec:
    name: str
    fn: Callable
    kind: str                 # "single" (one sample) or "pair" (two samples)
    low: float = 0.0          # parameter value at magnitude 0
    high: float = 0.0         # parameter value at magnitude 1
    allowed: frozenset = ALL  # modalities the operation may touch
    synced: bool = False      # True: one shared transform for all channels
    note: str = ""

    def value(self, m):
        """Map the shared magnitude m in [0, 1] to this operation's parameter."""
        return self.low + m * (self.high - self.low)


OPS = {
    spec.name: spec
    for spec in [
        # ---- magnitude domain (applied per channel, only on allowed ones) ----
        OpSpec("identity", magnitude.identity, "single",
               note="no change"),
        OpSpec("jitter", magnitude.jitter, "single", 0.0, 0.1,
               note="noise sigma, relative to channel std"),
        OpSpec("scaling", magnitude.scaling, "single", 0.0, 0.4,
               note="sigma of the N(1, sigma) factor; EDA peak height relates to pain, keep low"),
        OpSpec("flip", magnitude.flip, "single",
               allowed=frozenset({"ecg", "emg"}),
               note="sign inversion; not EDA (conductance is never negative)"),
        OpSpec("magnitude_warp", magnitude.magnitude_warp, "single", 0.0, 0.5,
               note="sigma of the smooth amplitude curve"),
        # ---- time domain (one shared mapping for all channels) ----
        OpSpec("time_warp", time.time_warp, "single", 0.0, 0.5, synced=True,
               note="sigma of the speed curve; strong values distort heart rate"),
        OpSpec("window_warp", time.window_warp, "single", 0.0, 0.3, synced=True,
               note="size of the warped window as a fraction of the length"),
        OpSpec("window_slice", time.window_slice, "single", 1.0, 0.5, synced=True,
               note="fraction of the window kept (1.0 = nothing cut)"),
        OpSpec("window_mask", time.window_mask, "single", 0.0, 0.2, synced=True,
               note="masked fraction of the window; can hide the pain response"),
        # ---- pairwise ----
        OpSpec("mixup", pairwise.mixup, "pair", 0.0, 0.4,
               note="alpha of Beta(alpha, alpha)"),
        OpSpec("modmix", pairwise.modmix, "pair", 0.0, 1.0,
               note="share of modalities swapped in from the second sample"),
        OpSpec("cutmix_short", pairwise.cutmix_short, "pair", 0.0, 1.0,
               note="CutMix with the segment capped at 30 % of the window"),
    ]
}
