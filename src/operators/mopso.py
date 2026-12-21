"""Discrete categorical-logit MOPSO building blocks for NAS-Bench-201.

This is the approved minimal implementation design, not an equation recovered
from the absent project-formulation Section 2.5. It proposes positions using
six categorical edge variables and stores five velocity logits per edge.
Benchmark evaluation, repair, archive access, and budget enforcement remain the
responsibility of the shared search infrastructure.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Real
from typing import Sequence

import numpy as np

from src.representation import Arch, N_EDGES, N_OPS, as_arch
from src.selection.constrained_environmental import constrained_environmental_selection
from src.selection.constrained_selection import (
    constrained_dominates,
    constrained_non_dominated_sort,
)


@dataclass(frozen=True)
class MOPSOParameters:
    """Required coefficients for the categorical-logit velocity update.

    No coefficient or velocity-limit defaults are supplied. ``inertia``,
    ``cognitive``, ``social``, and ``velocity_limit`` must be provided by the
    caller from an approved experiment configuration.
    """

    inertia: float
    cognitive: float
    social: float
    velocity_limit: float

    def __post_init__(self) -> None:
        for name in ("inertia", "cognitive", "social", "velocity_limit"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite non-negative number")
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if self.velocity_limit == 0:
            raise ValueError("velocity_limit must be positive")


@dataclass(frozen=True, eq=False)
class Particle:
    """Evaluated particle state, with identity, current position, and pbest.

    ``velocity`` has shape ``(6, 5)``. Row ``e`` contains the operation logits
    for edge ``e``. The array is copied and made read-only on construction so a
    move or survivor operation cannot silently alter another particle's state.
    """

    particle_id: int
    position: Arch
    velocity: np.ndarray
    personal_best_position: Arch
    personal_best_objectives: tuple[float, float]
    personal_best_violation: float

    def __post_init__(self) -> None:
        if (isinstance(self.particle_id, (bool, np.bool_))
                or not isinstance(self.particle_id, (int, np.integer))
                or self.particle_id < 0):
            raise ValueError("particle_id must be a non-negative integer")
        position = as_arch(self.position)
        pbest_position = as_arch(self.personal_best_position)
        velocity = _velocity_array(self.velocity).copy()
        velocity.flags.writeable = False
        objectives = _objective_pair(self.personal_best_objectives)
        violation = _violation(self.personal_best_violation)
        object.__setattr__(self, "particle_id", int(self.particle_id))
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "personal_best_position", pbest_position)
        object.__setattr__(self, "velocity", velocity)
        object.__setattr__(self, "personal_best_objectives", objectives)
        object.__setattr__(self, "personal_best_violation", violation)


def _rng(rng: np.random.Generator) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")


def _velocity_limit(value: Real) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError("velocity_limit must be a finite positive number")
    return float(value)


def _velocity_array(velocity) -> np.ndarray:
    try:
        values = np.asarray(velocity, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("velocity must be a finite numeric array with shape (6, 5)") from exc
    if values.shape != (N_EDGES, N_OPS) or not np.isfinite(values).all():
        raise ValueError("velocity must be a finite numeric array with shape (6, 5)")
    return values


def _objective_pair(objectives) -> tuple[float, float]:
    try:
        values = np.asarray(objectives, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("objectives must contain two finite numbers") from exc
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("objectives must contain two finite numbers")
    return float(values[0]), float(values[1])


def _violation(value: Real) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value < 0):
        raise ValueError("violation must be a finite non-negative number")
    return float(value)


def _parameters(
    inertia: Real,
    cognitive: Real,
    social: Real,
    velocity_limit: Real,
) -> MOPSOParameters:
    return MOPSOParameters(inertia, cognitive, social, velocity_limit)


def initialize_particle(
    position,
    objectives,
    violation: float,
    *,
    particle_id: int,
    velocity_limit: float,
    velocity=None,
) -> Particle:
    """Create an evaluated particle, with zero velocity unless supplied.

    The initial position and its objective/violation values become the personal
    best. An optional velocity is clipped to the explicitly supplied limit.
    """
    limit = _velocity_limit(velocity_limit)
    position = as_arch(position)
    initial_velocity = np.zeros((N_EDGES, N_OPS), dtype=float) if velocity is None else clip_velocity(velocity, limit)
    return Particle(
        particle_id=particle_id,
        position=position,
        velocity=initial_velocity,
        personal_best_position=position,
        personal_best_objectives=_objective_pair(objectives),
        personal_best_violation=_violation(violation),
    )


def clip_velocity(velocity, velocity_limit: float) -> np.ndarray:
    """Return a clipped copy of a finite ``(6, 5)`` velocity array."""
    limit = _velocity_limit(velocity_limit)
    return np.clip(_velocity_array(velocity), -limit, limit)


def operation_probabilities(velocity, velocity_limit: float) -> np.ndarray:
    """Convert clipped operation logits to row-wise softmax probabilities."""
    clipped = clip_velocity(velocity, velocity_limit)
    shifted = clipped - np.max(clipped, axis=1, keepdims=True)
    weights = np.exp(shifted)
    totals = weights.sum(axis=1, keepdims=True)
    probabilities = weights / totals
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0)):
        raise FloatingPointError("softmax produced invalid operation probabilities")
    return probabilities


def sample_position(velocity, velocity_limit: float, rng: np.random.Generator) -> Arch:
    """Sample one valid operation for each edge using the supplied generator."""
    _rng(rng)
    probabilities = operation_probabilities(velocity, velocity_limit)
    codes = tuple(int(rng.choice(N_OPS, p=row)) for row in probabilities)
    return as_arch(codes)


def _velocity_from_coefficients(
    position: Arch,
    personal_best: Arch,
    leader: Arch,
    velocity: np.ndarray,
    *,
    r_cognitive: np.ndarray,
    r_social: np.ndarray,
    parameters: MOPSOParameters,
) -> np.ndarray:
    """Apply the approved one-hot categorical-logit equation.

    One scalar random coefficient is used per edge for each attraction term,
    then broadcast across that edge's five operation logits.
    """
    current = np.eye(N_OPS, dtype=float)[np.asarray(position, dtype=np.int64)]
    pbest = np.eye(N_OPS, dtype=float)[np.asarray(personal_best, dtype=np.int64)]
    social_best = np.eye(N_OPS, dtype=float)[np.asarray(leader, dtype=np.int64)]
    cognitive_delta = pbest - current
    social_delta = social_best - current
    updated = (
        parameters.inertia * velocity
        + parameters.cognitive * r_cognitive[:, None] * cognitive_delta
        + parameters.social * r_social[:, None] * social_delta
    )
    return np.clip(updated, -parameters.velocity_limit, parameters.velocity_limit)


def update_velocity(
    position,
    personal_best,
    leader,
    velocity,
    *,
    inertia: float,
    cognitive: float,
    social: float,
    velocity_limit: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Update and clip a particle's six-by-five categorical velocity matrix.

    The formula is ``wV + c1*r1*(onehot(pbest)-onehot(x)) +
    c2*r2*(onehot(leader)-onehot(x))``. Independent ``r1`` and ``r2`` values
    are drawn per edge from the supplied RNG and broadcast over its operation
    logits. All four coefficients/limits are required explicit inputs.
    """
    _rng(rng)
    params = _parameters(inertia, cognitive, social, velocity_limit)
    position = as_arch(position)
    personal_best = as_arch(personal_best)
    leader = as_arch(leader)
    values = _velocity_array(velocity)
    r_cognitive = rng.random(N_EDGES)
    r_social = rng.random(N_EDGES)
    return _velocity_from_coefficients(
        position, personal_best, leader, values,
        r_cognitive=r_cognitive, r_social=r_social, parameters=params,
    )


def select_leader(
    objectives,
    violations,
    rng: np.random.Generator,
) -> int:
    """Uniformly select an original row index from the CDP rank-1 set."""
    _rng(rng)
    fronts, _ = constrained_non_dominated_sort(objectives, violations)
    if not fronts or len(fronts[0]) == 0:
        raise ValueError("leader selection requires a non-empty population")
    return int(rng.choice(fronts[0]))


def move_particle(
    particle: Particle,
    leader,
    *,
    inertia: float,
    cognitive: float,
    social: float,
    velocity_limit: float,
    rng: np.random.Generator,
) -> Particle:
    """Return a moved particle with its new position and velocity attached."""
    if not isinstance(particle, Particle):
        raise TypeError("particle must be a Particle")
    leader = as_arch(leader)
    velocity = update_velocity(
        particle.position,
        particle.personal_best_position,
        leader,
        particle.velocity,
        inertia=inertia,
        cognitive=cognitive,
        social=social,
        velocity_limit=velocity_limit,
        rng=rng,
    )
    position = sample_position(velocity, velocity_limit, rng)
    return replace(particle, position=position, velocity=velocity)


def _rank_one_indices(objectives, violations) -> np.ndarray:
    fronts, _ = constrained_non_dominated_sort(objectives, violations)
    if not fronts or len(fronts[0]) == 0:
        raise ValueError("leader selection requires a non-empty population")
    return fronts[0]


def move_population(
    particles: Sequence[Particle],
    objectives,
    violations,
    *,
    inertia: float,
    cognitive: float,
    social: float,
    velocity_limit: float,
    rng: np.random.Generator,
) -> tuple[list[Particle], np.ndarray]:
    """Move each particle toward a uniformly selected CDP rank-1 leader.

    Inputs and outputs preserve particle row order. Returns moved particles and
    the original population row index of each selected leader.
    """
    _rng(rng)
    params = _parameters(inertia, cognitive, social, velocity_limit)
    particles = list(particles)
    if not particles:
        raise ValueError("particles must be non-empty")
    if any(not isinstance(particle, Particle) for particle in particles):
        raise TypeError("every item in particles must be a Particle")
    values = np.asarray(objectives, dtype=float)
    violations_array = np.asarray(violations, dtype=float)
    if len(particles) != len(values) or len(particles) != len(violations_array):
        raise ValueError("particles, objectives, and violations must have equal lengths")
    leaders = _rank_one_indices(values, violations_array)
    moved: list[Particle] = []
    selected_leaders = np.empty(len(particles), dtype=np.int64)
    for i, particle in enumerate(particles):
        leader_index = int(rng.choice(leaders))
        selected_leaders[i] = leader_index
        moved.append(move_particle(
            particle,
            particles[leader_index].position,
            inertia=params.inertia,
            cognitive=params.cognitive,
            social=params.social,
            velocity_limit=params.velocity_limit,
            rng=rng,
        ))
    return moved, selected_leaders


def update_personal_best(
    particle: Particle,
    evaluated_position,
    objectives,
    violation: float,
) -> Particle:
    """Attach an evaluated (possibly repaired) position and update its pbest.

    The incumbent changes only when the new candidate CDP-dominates it. If the
    two candidates are mutually non-dominating, equally infeasible, or equal in
    objectives and violation, the incumbent personal best is retained.
    """
    if not isinstance(particle, Particle):
        raise TypeError("particle must be a Particle")
    position = as_arch(evaluated_position)
    current_objectives = _objective_pair(objectives)
    current_violation = _violation(violation)
    if constrained_dominates(
        current_objectives, current_violation,
        particle.personal_best_objectives, particle.personal_best_violation,
    ):
        pbest_position = position
        pbest_objectives = current_objectives
        pbest_violation = current_violation
    else:
        pbest_position = particle.personal_best_position
        pbest_objectives = particle.personal_best_objectives
        pbest_violation = particle.personal_best_violation
    return Particle(
        particle_id=particle.particle_id,
        position=position,
        velocity=particle.velocity,
        personal_best_position=pbest_position,
        personal_best_objectives=pbest_objectives,
        personal_best_violation=pbest_violation,
    )


def select_survivors(
    particles: Sequence[Particle],
    objectives,
    violations,
    mu: int,
) -> tuple[list[Particle], np.ndarray, np.ndarray, np.ndarray]:
    """Select constrained survivors and preserve each survivor's particle state.

    Returns ``(survivors, selected_indices, ranks, crowding)``. The indices are
    the original rows in the supplied aligned arrays and particle sequence.
    """
    particles = list(particles)
    if any(not isinstance(particle, Particle) for particle in particles):
        raise TypeError("every item in particles must be a Particle")
    values = np.asarray(objectives, dtype=float)
    violation_values = np.asarray(violations, dtype=float)
    if len(particles) != len(values) or len(particles) != len(violation_values):
        raise ValueError("particles, objectives, and violations must have equal lengths")
    selected, ranks, crowding = constrained_environmental_selection(
        values, violation_values, mu
    )
    return [particles[int(i)] for i in selected], selected, ranks, crowding


__all__ = [
    "MOPSOParameters",
    "Particle",
    "initialize_particle",
    "clip_velocity",
    "operation_probabilities",
    "sample_position",
    "update_velocity",
    "select_leader",
    "move_particle",
    "move_population",
    "update_personal_best",
    "select_survivors",
]
