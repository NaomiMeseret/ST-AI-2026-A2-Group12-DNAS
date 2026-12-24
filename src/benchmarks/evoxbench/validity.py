"""Strict reasons-based validity checks for internal NATS size encodings."""
from __future__ import annotations

from typing import Any

import numpy as np

from .encoding import N_CHOICES, N_GENES, _is_int


def validity_errors(x: Any) -> list[str]:
    if not isinstance(x, (tuple, list, np.ndarray)):
        return [f"must be a tuple, list or 1-D array, got {type(x).__name__}"]
    if isinstance(x, np.ndarray) and x.ndim != 1:
        return ["array must be one-dimensional"]
    if len(x) != N_GENES:
        return [f"length must be {N_GENES}, got {len(x)}"]
    if not all(_is_int(value) for value in x):
        return ["all genes must be integers; bool and float are rejected"]
    errors = []
    for position, value in enumerate(x):
        if not 0 <= int(value) < N_CHOICES:
            errors.append(f"gene {position} must be in 0..{N_CHOICES - 1}, got {value}")
    return errors


def is_valid(x: Any) -> bool:
    return not validity_errors(x)
