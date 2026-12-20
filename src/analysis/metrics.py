"""HV and IGD metrics (T15). Both objectives (validation error, FLOPs) are minimised.

Interface assumptions (to confirm with Naomi / Mahi):
  ranges  : dict {"f1_min","f1_max","f2_min","f2_max"} over the whole space (Naomi, T5); f1 = error, f2 = FLOPs
  history : list of records in evaluation order, each {"arch": tuple/str, "error": float, "flops": float}
            (Mahi, docs/log_format.md). One record per benchmark call.
  exact   : exact-front records (Naomi, T5), each
            {"index": int, "encoding": [6 ints], "objectives": [f1, f2], "feasible": bool}
            (a plain array of (f1, f2) rows is also accepted, e.g. in tests)
"""
import numpy as np

REF = (1.1, 1.1)


def scale(points, ranges):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    lo = np.array([ranges["f1_min"], ranges["f2_min"]])
    hi = np.array([ranges["f1_max"], ranges["f2_max"]])
    return (p - lo) / (hi - lo)


def exact_objectives(exact):
    """(f1, f2) rows from exact-front records, or from a plain array."""
    if len(exact) and isinstance(exact[0], dict):
        return np.array([r["objectives"] for r in exact], dtype=float)
    return np.asarray(exact, dtype=float).reshape(-1, 2)


def infeasible_on_front(exact):
    """Records on the exact front that fail the feasibility rule (to be reported, T5)."""
    return [r for r in exact if isinstance(r, dict) and not r["feasible"]]


def non_dominated(points):
    """Return the non-dominated rows (minimisation), duplicates removed."""
    p = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    keep = []
    for i, a in enumerate(p):
        dominated = np.any(np.all(p <= a, axis=1) & np.any(p < a, axis=1))
        if not dominated:
            keep.append(i)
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


def hv_fraction(run_points, exact_points, ranges, ref=REF):
    """HV(run) / HV(exact front), in min-max scaled space."""
    ex = exact_objectives(exact_points)
    return hypervolume_2d(scale(run_points, ranges), ref) / hypervolume_2d(scale(ex, ranges), ref)


def igd(run_points, exact_points, ranges):
    """Mean distance from each distinct exact-front vector to its nearest run point (scaled). Lower is better."""
    e = np.unique(scale(exact_objectives(exact_points), ranges), axis=0)
    r = scale(run_points, ranges)
    d = np.linalg.norm(e[:, None, :] - r[None, :, :], axis=2)
    return float(d.min(axis=1).mean())


def evaluated_at_checkpoint(history, n, count="unique"):
    """Records seen up to checkpoint n.
    count="unique": stop when n distinct architectures were evaluated (all methods except cache-off).
    count="calls" : first n benchmark calls (cache-off; label results 'equal calls').
    Returns (points, reached) where reached=False if the run ended before n (compare at last common count).
    """
    pts, seen = [], set()
    for rec in history:
        if count == "calls":
            if len(pts) >= n:
                break
        else:
            if rec["arch"] not in seen and len(seen) >= n:
                break
        seen.add(rec["arch"])
        pts.append((rec["error"], rec["flops"]))
    reached = (len(pts) >= n) if count == "calls" else (len(seen) >= n)
    return np.array(pts).reshape(-1, 2), reached


def metrics_at(history, n, exact_points, ranges, count="unique"):
    """Scored output = non-dominated set of everything evaluated up to checkpoint n."""
    pts, reached = evaluated_at_checkpoint(history, n, count)
    front = non_dominated(pts) if len(pts) else pts
    if len(front) == 0:
        return {"hv_frac": 0.0, "igd": float("nan"), "front_size": 0, "reached": reached}
    return {"hv_frac": hv_fraction(front, exact_points, ranges),
            "igd": igd(front, exact_points, ranges),
            "front_size": len(front), "reached": reached}