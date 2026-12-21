"""MOACO pheromone and ant-construction operators for NAS-Bench-201 cells."""
from __future__ import annotations

import numpy as np

from src.representation import Arch, N_EDGES, N_OPS, as_arch


def initialize_pheromones(tau0: float = 1.0) -> np.ndarray:
    """Create a ``(6, 5)`` pheromone matrix filled with ``tau0``."""
    if isinstance(tau0, (bool, np.bool_)) or not isinstance(
        tau0, (int, float, np.integer, np.floating)
    ) or not np.isfinite(tau0) or tau0 <= 0:
        raise ValueError("tau0 must be a finite positive number")
    return np.full((N_EDGES, N_OPS), float(tau0), dtype=np.float64)


def ant_construction_probabilities(
    pheromones: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> np.ndarray:
    """Return normalized operation probabilities for each edge.

    A7 specifies no heuristic function, so eta is one for every edge and
    operation. The implemented expression is tau**alpha * 1**beta, normalized
    independently across the five operations in each edge row.
    """
    tau = np.asarray(pheromones, dtype=np.float64)
    if tau.shape != (N_EDGES, N_OPS):
        raise ValueError("pheromones must have shape (6, 5)")
    if not np.isfinite(tau).all() or np.any(tau <= 0):
        raise ValueError("pheromones must be finite and positive")
    for name, value in (("alpha", alpha), ("beta", beta)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")

    # eta_ij = 1; work in log space to avoid overflow for configurable alpha.
    log_weight = float(alpha) * np.log(tau)
    log_weight -= log_weight.max(axis=1, keepdims=True)
    weights = np.exp(log_weight)
    return weights / weights.sum(axis=1, keepdims=True)


def construct_ant(
    pheromones: np.ndarray,
    rng: np.random.Generator,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> Arch:
    """Sample one operation per edge using the normalized A7 probabilities."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    probabilities = ant_construction_probabilities(pheromones, alpha=alpha, beta=beta)
    return as_arch(tuple(
        int(rng.choice(N_OPS, p=probabilities[edge])) for edge in range(N_EDGES)
    ))


def update_pheromones(
    pheromones: np.ndarray,
    pareto_front,
    *,
    rho: float = 0.1,
    tau_min: float = 1e-6,
) -> np.ndarray:
    """Apply evaporation and front-frequency reinforcement, then clamp positive.

    For each edge/operation, reinforcement is the fraction of current Pareto
    front encodings containing that operation. An empty front contributes zero.
    """
    tau = np.asarray(pheromones, dtype=np.float64)
    if tau.shape != (N_EDGES, N_OPS):
        raise ValueError("pheromones must have shape (6, 5)")
    if not np.isfinite(tau).all() or np.any(tau < 0):
        raise ValueError("pheromones must be finite and non-negative")
    for name, value in (("rho", rho), ("tau_min", tau_min)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    if tau_min <= 0:
        raise ValueError("tau_min must be positive")

    rows = np.asarray(pareto_front)
    if rows.size == 0:
        reinforcement = np.zeros_like(tau)
    else:
        try:
            fronts = [as_arch(row) for row in rows]
        except (TypeError, ValueError) as exc:
            raise ValueError("pareto_front must contain valid six-operation encodings") from exc
        reinforcement = np.zeros_like(tau)
        for edge in range(N_EDGES):
            reinforcement[edge] = (
                np.bincount([arch[edge] for arch in fronts], minlength=N_OPS) / len(fronts)
            )

    return np.maximum((1.0 - float(rho)) * tau + reinforcement, float(tau_min))


def moaco_offspring_count(lam: int, gamma: float = 0.3) -> int:
    """Return A7's ant-proposal allocation ``floor(gamma * lambda)``."""
    if isinstance(lam, (bool, np.bool_)) or not isinstance(lam, (int, np.integer)) or lam < 0:
        raise ValueError("lam must be a non-negative integer")
    if isinstance(gamma, (bool, np.bool_)) or not isinstance(
        gamma, (int, float, np.integer, np.floating)
    ) or not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be a finite number in [0, 1]")
    return int(np.floor(float(gamma) * int(lam)))
