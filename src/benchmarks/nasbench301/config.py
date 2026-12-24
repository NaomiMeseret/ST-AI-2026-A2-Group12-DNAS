"""Fixed settings of the NAS-Bench-301 integration (task A.1 / A.6).

Items marked [verify] come from the NAS-Bench-301 paper / repository as remembered and
could not be checked offline. Check them against the downloaded benchmark before any
reported run (docs/nasbench301_setup.md, checklist).
"""
from __future__ import annotations

from dataclasses import dataclass

BENCHMARK_VERSION = "1.0"
DATASET = "cifar10"
SURROGATE_FAMILY = "xgb"                 # xgb_v1.0 is the accuracy surrogate used here [verify]
SURROGATE_VERSION = "1.0"
SURROGATE_DIRNAME = "nb_models_1.0"      # Official example.py model bundle directory
SURROGATE_SUBDIR = "xgb_v1.0"            # Official NAS-Bench-301 example.py
DEFAULT_DATA_DIR = "data/nasbench301"
N_OBJECTIVES = 2                         # (1 - val_acc, FLOPs), both minimised


@dataclass(frozen=True)
class FlopsConfig:
    """Fixed network used for the FLOPs objective.

    One multiply-accumulate (MAC) counts as one FLOP. Counted layers are every Conv2d
    and the final Linear layer; BatchNorm, ReLU, pooling, additions, concatenation and
    the auxiliary head are excluded. ``count_flops`` reports MFLOPs (millions of these
    one-MAC FLOPs), matching the NAS-Bench-201 objective unit. The fixed input is
    32x32 CIFAR-10. The official NAS-Bench-301 API specifies 8 layers and 32 initial
    channels in its fixed hyperparameters; the model details are independently checked
    against the official DARTS implementation in tests.
    """

    layers: int = 8
    init_channels: int = 32
    image_size: int = 32
    in_channels: int = 3
    n_classes: int = 10
    stem_multiplier: int = 3

    def __post_init__(self):
        for name in ("layers", "init_channels", "image_size", "in_channels", "n_classes", "stem_multiplier"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.layers < 3:
            raise ValueError("layers must be at least 3 (two reduction cells)")
        if self.init_channels % 2:
            raise ValueError("init_channels must be even (FactorizedReduce halves channels)")


DEFAULT_FLOPS = FlopsConfig()
