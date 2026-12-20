"""Feasibility check and repair of infeasible proposals.

VALID means six codes in 0..4 (every valid code is a NAS-Bench-201 record).
FEASIBLE means valid AND a path of non-zero edges from node 0 to node 3. The
feasibility rule is this study's own constraint, not a NAS-Bench-201 rule.

Two independent steps, applied in this order by `repair`:

1. `repair_range`: a malformed vector (out-of-range or float codes) is clipped /
   rounded into {0, ..., 4}. A vector that cannot be read as six numbers
   (wrong length, not a tuple/list/1-D array, NaN, bool, string) is not
   repairable and `None` is returned.
2. `repair_connectivity`: a valid cell with no path of non-zero edges from
   node 0 to node 3 is repaired by turning ONE zero edge into a random non-zero
   operation (the smallest possible change). A connected cell is returned
   unchanged and no random number is drawn.

Neither step draws random numbers unless a repair actually happens, so enabling
the option cannot shift the random streams of runs that never need repair.
"""
from __future__ import annotations

import numpy as np

from .encoding import N_EDGES, N_OPS, Arch, as_arch


def is_connected(x) -> bool:
    """True iff a path of non-zero edges leads from node 0 to node 3.

    Edge order: x1 = 0->1, x2 = 0->2, x3 = 1->2, x4 = 0->3, x5 = 1->3, x6 = 2->3.
    Every operation except code 0 (zero) counts as a connection.
    """
    x1, x2, x3, x4, x5, x6 = (v != 0 for v in as_arch(x))
    return x4 or (x1 and x5) or (x2 and x6) or (x1 and x3 and x6)


def is_feasible(x) -> bool:
    """Valid AND connected (a path of non-zero edges from node 0 to node 3)."""
    from .encoding import is_valid
    return is_valid(x) and is_connected(x)


def repair_range(x) -> Arch | None:
    """Clip a malformed six-number vector into {0, ..., 4}, or return None."""
    if not isinstance(x, (tuple, list, np.ndarray)):
        return None
    if isinstance(x, np.ndarray) and x.ndim != 1:
        return None
    try:
        items = list(x)
    except TypeError:
        return None
    if len(items) != N_EDGES:
        return None
    repaired = []
    for v in items:
        if isinstance(v, (bool, np.bool_)):
            return None
        if isinstance(v, (int, np.integer)):
            number = int(v)
        elif isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return None
            number = int(round(float(v)))
        else:
            return None
        repaired.append(min(max(number, 0), N_OPS - 1))
    return tuple(repaired)


def repair_connectivity(x, rng: np.random.Generator) -> Arch:
    """Return x if connected; otherwise change one zero edge to a non-zero code."""
    arch = as_arch(x)
    if is_connected(arch):
        return arch
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}")
    # Connectivity depends only on which edges are zero, so test with code 1.
    fixers = [k for k in range(N_EDGES) if is_connected(arch[:k] + (1,) + arch[k + 1:])]
    k = fixers[int(rng.integers(len(fixers)))]       # never empty: edge 0->3 always fixes
    code = int(rng.integers(1, N_OPS))               # 1..4
    return arch[:k] + (code,) + arch[k + 1:]


def repair(x, rng: np.random.Generator, connectivity: bool = True) -> Arch | None:
    """Range repair, then (optionally) connectivity repair. None = not repairable."""
    arch = repair_range(x)
    if arch is None:
        return None
    return repair_connectivity(arch, rng) if connectivity else arch
