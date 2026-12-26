"""Convert NATS-size indices to display widths and back.

The EvoXBench v1.0.5 problem boundary accepts the internal categorical indices;
these helpers are for displaying and round-tripping the corresponding widths.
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
