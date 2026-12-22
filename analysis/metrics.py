"""HV and IGD metrics (T15). Both objectives (f1 = validation error, f2 = FLOPs) are minimised.

Inputs follow Naomi's analysis/exact_front.py artifacts (results/processed/exact/<dataset>.json):
  "normalization_bounds": {"f1_min","f1_max","f2_min","f2_max"}
  "exact_front": [{"index","encoding","f1","f2","feasible"}, ...]
Run histories are lists of (f1, f2) evaluation records in evaluation order (see compute_metrics.py).
"""
import json
import numpy as np

REF = (1.1, 1.1)


def load_exact(path):
    """Return (front_records, ranges) from one exact-front artifact."""
    with open(path) as f:
        art = json.load(f)
    return art["exact_front"], art["normalization_bounds"]


def scale(points, ranges):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    lo = np.array([ranges["f1_min"], ranges["f2_min"]])
    hi = np.array([ranges["f1_max"], ranges["f2_max"]])
    return (p - lo) / (hi - lo)


def exact_objectives(exact):
    """(f1, f2) rows from exact-front records (f1/f2 keys), or from a plain array."""
    if len(exact) and isinstance(exact[0], dict):
        return np.array([[r["f1"], r["f2"]] for r in exact], dtype=float)
    return np.asarray(exact, dtype=float).reshape(-1, 2)


def infeasible_on_front(exact):
    """Records on the exact front that fail the feasibility rule (to be reported, T5)."""
    return [r for r in exact if isinstance(r, dict) and not r["feasible"]]


def non_dominated(points):
    """Return the non-dominated rows (minimisation), duplicates removed."""
    p = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)

    if len(p) <= 1:
        return p

    # Sort by f1, then f2. In 2D, a point is non-dominated
    # only if its f2 is strictly better than all earlier points.
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    keep = []
    best_f2 = float("inf")

    for i, (_, f2) in enumerate(p):
        if f2 < best_f2:
            keep.append(i)
            best_f2 = f2

    return p[keep]


def hypervolume_2d(points, ref=REF):
    """Area dominated by `points` and bounded by `ref` (points already scaled)."""
    p = non_dominated(points)
    p = p[np.all(p < np.asarray(ref), axis=1)]
    if len(p) == 0:
        return 0.0
    p = p[np.argsort(p[:, 0])]
    xs = np.append(p[1:, 0], ref[0])
    return float(np.sum((xs - p[:, 0]) * (ref[1] - p[:, 1])))


def hv_fraction(run_points, exact, ranges, ref=REF):
    """HV(run) / HV(exact front), in min-max scaled space."""
    ex = exact_objectives(exact)
    return hypervolume_2d(scale(run_points, ranges), ref) / hypervolume_2d(scale(ex, ranges), ref)


def igd(run_points, exact, ranges):
    """Mean distance from each distinct exact-front vector to its nearest run point (scaled). Lower is better."""
    e = np.unique(scale(exact_objectives(exact), ranges), axis=0)
    r = scale(run_points, ranges)
    d = np.linalg.norm(e[:, None, :] - r[None, :, :], axis=2)
    return float(d.min(axis=1).mean())


def evaluated_at_checkpoint(history, n, count="unique"):
    """Points seen up to checkpoint n. history items: {"key": hashable id, "f1": .., "f2": ..}.
    count="unique": stop when n distinct architectures were evaluated (all methods except cache-off).
    count="calls" : first n benchmark calls (cache-off; label results 'equal calls').
    Returns (points, reached); reached=False if the run ended before n.
    """
    pts, seen = [], set()
    for rec in history:
        if count == "calls":
            if len(pts) >= n:
                break
        elif rec["key"] not in seen and len(seen) >= n:
            break
        seen.add(rec["key"])
        pts.append((rec["f1"], rec["f2"]))
    reached = (len(pts) >= n) if count == "calls" else (len(seen) >= n)
    return np.array(pts).reshape(-1, 2), reached


def metrics_at(history, n, exact, ranges, count="unique"):
    """Scored output = non-dominated set of everything evaluated up to checkpoint n."""
    pts, reached = evaluated_at_checkpoint(history, n, count)
    front = non_dominated(pts) if len(pts) else pts
    if len(front) == 0:
        return {"hv_frac": 0.0, "igd": float("nan"), "front_size": 0, "reached": reached}
    return {"hv_frac": hv_fraction(front, exact, ranges), "igd": igd(front, exact, ranges),
            "front_size": len(front), "reached": reached}