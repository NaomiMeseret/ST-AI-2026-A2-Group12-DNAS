"""Static additive penalty for a positive latency limit."""
from __future__ import annotations

from numbers import Real

import numpy as np

WEIGHTS = (0.1, 1.0, 10.0, 100.0)


def penalized_objectives(objectives, violations, latency_cap, weight):
    """Add the same normalized violation penalty to both original objectives.

    ``violations`` contains max(0, latency - latency_cap), in the cap's unit.
    The input objective matrix remains unchanged.
    """
    if (isinstance(latency_cap, (bool, np.bool_)) or not isinstance(latency_cap, Real)
            or not np.isfinite(latency_cap) or latency_cap <= 0):
        raise ValueError("latency_cap must be finite and positive")
    if isinstance(weight, (bool, np.bool_)) or not isinstance(weight, Real) or weight not in WEIGHTS:
        raise ValueError(f"penalty_weight must be one of {WEIGHTS}")
    values = np.asarray(objectives, dtype=float)
    cv = np.asarray(violations, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or cv.shape != (len(values),):
        raise ValueError("objectives must be (N, 2) and violations must be (N,)")
    if not np.isfinite(values).all() or not np.isfinite(cv).all() or np.any(cv < 0):
        raise ValueError("objectives and non-negative violations must be finite")
    return values + float(weight) * (cv / float(latency_cap))[:, None]
