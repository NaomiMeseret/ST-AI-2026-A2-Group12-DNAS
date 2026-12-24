"""Convert internal NATS-size choice indices to published channel widths.

The internal representation is five categorical indices. [verify] EvoXBench's
package boundary uses the corresponding channel-width values in this exact order.
"""
from __future__ import annotations

from typing import Iterable

from .config import ARCH_CHOICES, N_GENES
from .encoding import Arch, _is_int, as_arch


def decode(x: Iterable[int]) -> tuple[int, int, int, int, int]:
    arch = as_arch(x)
    return tuple(ARCH_CHOICES[index] for index in arch)  # type: ignore[return-value]


def encode(widths: Iterable[int]) -> Arch:
    values = tuple(widths)
    if len(values) != N_GENES:
        raise ValueError(f"NATS size architecture must have {N_GENES} channel values")
    if not all(_is_int(value) for value in values):
        raise ValueError("NATS channel widths must be integers")
    lookup = {width: index for index, width in enumerate(ARCH_CHOICES)}
    try:
        return as_arch(tuple(lookup[value] for value in values))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid NATS channel widths: {values!r}") from exc
