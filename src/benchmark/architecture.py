"""NAS-Bench-201 architecture string conversion."""
from __future__ import annotations

from src.representation import Arch, as_arch


_OPERATION_NAMES = (
    "none",
    "skip_connect",
    "nor_conv_1x1",
    "nor_conv_3x3",
    "avg_pool_3x3",
)


def arch_to_benchmark_string(x: Arch) -> str:
    """Convert a valid six-operation architecture to the benchmark format."""
    arch = as_arch(x)
    operations = tuple(_OPERATION_NAMES[code] for code in arch)
    x1, x2, x3, x4, x5, x6 = operations
    return (
        f"|{x1}~0|+|{x2}~0|{x3}~1|"
        f"+|{x4}~0|{x5}~1|{x6}~2|"
    )
