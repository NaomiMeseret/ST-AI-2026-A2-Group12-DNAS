"""Project normalization and BoTorch maximization transforms."""
from __future__ import annotations

import numpy as np


def normalize_minimization(values, bounds):
    values = np.asarray(values, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("values must have shape (n, 2)")
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[1] < bounds[0]):
        raise ValueError("bounds must be finite [[min_f1,min_f2],[max_f1,max_f2]]")
    span = bounds[1] - bounds[0]
    if np.any(span <= 0):
        raise ValueError("each objective must have a positive normalization range")
    return (values - bounds[0]) / span


def to_botorch_maximization(values, bounds):
    """Minimization objectives -> normalized, negated maximization outcomes."""
    return -normalize_minimization(values, bounds)


def reference_to_botorch(reference=(1.1, 1.1)):
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (2,) or not np.isfinite(reference).all():
        raise ValueError("reference must contain two finite values")
    return -reference
