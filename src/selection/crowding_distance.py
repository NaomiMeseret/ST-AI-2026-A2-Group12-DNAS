"""Crowding-distance calculation for a single NSGA-II front."""
from __future__ import annotations

import numpy as np


def crowding_distance(F: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Return one crowding distance per front index, preserving its order.

    Each objective contributes its normalized neighbour gap. Objectives with
    no range within the front are skipped, and every point at a nonzero-range
    objective's minimum or maximum receives infinite distance.
    """
    F = np.asarray(F)
    if not np.isfinite(F).all():
        raise ValueError("F must contain only finite values")
    front = np.asarray(front)
    distances = np.zeros(len(front), dtype=float)

    if len(front) == 0:
        return distances

    for objective in range(2):
        # Keep local positions for output alignment; use original row indices
        # as the required deterministic tie-breaker.
        ordered_positions = sorted(
            range(len(front)),
            key=lambda position: (F[front[position], objective], front[position]),
        )
        ordered_values = [F[front[position], objective] for position in ordered_positions]
        minimum = ordered_values[0]
        maximum = ordered_values[-1]
        objective_range = maximum - minimum

        # A constant objective contributes nothing and creates no boundary
        # distinction within this front.
        if objective_range == 0:
            continue

        # All candidates tied at either extreme are boundary points.
        for position, value in zip(ordered_positions, ordered_values):
            if value == minimum or value == maximum:
                distances[position] = np.inf

        for sorted_position in range(1, len(front) - 1):
            output_position = ordered_positions[sorted_position]
            if np.isinf(distances[output_position]):
                continue
            previous_value = ordered_values[sorted_position - 1]
            next_value = ordered_values[sorted_position + 1]
            distances[output_position] += (next_value - previous_value) / objective_range

    return distances
