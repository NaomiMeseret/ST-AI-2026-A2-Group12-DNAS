"""Shared proposal-source adapters for the Phase 3 NSGA-II search.

Proposal sources only create architectures and carry source-specific metadata.
The search loop remains responsible for proposal validation, repair,
deduplication, evaluation, archive updates, and budget enforcement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from src.operators.moaco import (
    construct_ant,
    initialize_pheromones,
    update_pheromones,
)
from src.operators.mopso import (
    MOPSOParameters,
    Particle,
    initialize_particle,
    move_particle,
    select_leader,
    update_personal_best,
)
from src.representation import Arch, N_EDGES, N_OPS, as_arch
from src.selection.constrained_selection import constrained_non_dominated_sort
from src.selection.non_dominated_sort import fast_non_dominated_sort


@dataclass(frozen=True)
class ComponentProposal:
    """One architecture proposal and the metadata that belongs to its row."""

    architecture: object
    source: str
    state: object | None = None


class ProposalComponent(Protocol):
    """Interface implemented by each optional proposal source."""

    name: str

    def begin_generation(
        self,
        population: np.ndarray,
        objectives: np.ndarray,
        violations: np.ndarray,
        count: int,
        rng: np.random.Generator,
        *,
        cdp_enabled: bool,
    ) -> None: ...

    def propose(
        self,
        population: np.ndarray,
        objectives: np.ndarray,
        violations: np.ndarray,
        rng: np.random.Generator,
    ) -> ComponentProposal: ...

    def after_evaluation(
        self,
        proposal: ComponentProposal,
        architecture: Arch,
        objectives: tuple[float, float],
        violation: float,
    ) -> ComponentProposal: ...

    def state_for_nsga2(
        self,
        architecture: Arch,
        objectives: tuple[float, float],
        violation: float,
    ) -> object | None: ...

    def set_survivors(self, states: Sequence[object | None]) -> None: ...


def component_proposal_count(lam: int) -> int:
    """Return the approved 30% proposal allocation, rounded down."""
    if isinstance(lam, (bool, np.bool_)) or not isinstance(lam, (int, np.integer)) or lam < 0:
        raise ValueError("lam must be a non-negative integer")
    return int(np.floor(0.3 * int(lam)))


def _validate_count(count: int) -> int:
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("component proposal count must be a non-negative integer")
    return int(count)


class MOACOProposalComponent:
    """Adapter around the existing MOACO pheromone and ant operators."""

    name = "moaco"

    def __init__(
        self,
        *,
        alpha: float,
        beta: float,
        tau0: float,
        rho: float,
        tau_min: float,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.tau_min = tau_min
        self.pheromones = initialize_pheromones(tau0)
        self._remaining = 0

    def begin_generation(
        self, population, objectives, violations, count, rng, *, cdp_enabled
    ) -> None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        count = _validate_count(count)
        fronts = (
            constrained_non_dominated_sort(objectives, violations)[0]
            if cdp_enabled else fast_non_dominated_sort(objectives)
        )
        front = fronts[0] if fronts else np.empty(0, dtype=np.int64)
        self.pheromones = update_pheromones(
            self.pheromones, population[front], rho=self.rho, tau_min=self.tau_min
        )
        self._remaining = count

    def propose(self, population, objectives, violations, rng) -> ComponentProposal:
        if self._remaining <= 0:
            raise RuntimeError("MOACO proposal count was not prepared for this generation")
        self._remaining -= 1
        return ComponentProposal(
            construct_ant(self.pheromones, rng, alpha=self.alpha, beta=self.beta),
            self.name,
        )

    def after_evaluation(self, proposal, architecture, objectives, violation):
        return proposal

    def state_for_nsga2(self, architecture, objectives, violation):
        return None

    def set_survivors(self, states) -> None:
        return None


class MOPSOProposalComponent:
    """Adapter preserving MOPSO state while producing a fixed proposal share."""

    name = "mopso"

    def __init__(self, particles: Sequence[Particle], parameters: MOPSOParameters) -> None:
        self.particles = list(particles)
        if not self.particles or any(not isinstance(p, Particle) for p in self.particles):
            raise ValueError("MOPSO requires a non-empty sequence of particles")
        if not isinstance(parameters, MOPSOParameters):
            raise TypeError("parameters must be MOPSOParameters")
        ids = [particle.particle_id for particle in self.particles]
        if len(ids) != len(set(ids)):
            raise ValueError("initial MOPSO particle IDs must be unique")
        self.parameters = parameters
        self._source_indices: list[int] = []
        self._next_particle_id = max(p.particle_id for p in self.particles) + 1

    def begin_generation(
        self, population, objectives, violations, count, rng, *, cdp_enabled
    ) -> None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        count = _validate_count(count)
        if len(population) != len(self.particles):
            raise ValueError("particle and population rows must be aligned")
        if any(as_arch(row) != particle.position
               for row, particle in zip(population, self.particles)):
            raise ValueError("particle positions must match aligned population rows")
        self._source_indices = (
            rng.integers(0, len(self.particles), size=count, dtype=np.int64).tolist()
            if count else []
        )

    def propose(self, population, objectives, violations, rng) -> ComponentProposal:
        if not self._source_indices:
            raise RuntimeError("MOPSO proposal count was not prepared for this generation")
        source_index = self._source_indices.pop(0)
        source = self.particles[source_index]
        leader_index = select_leader(objectives, violations, rng)
        moved = move_particle(
            source,
            as_arch(population[leader_index]),
            inertia=self.parameters.inertia,
            cognitive=self.parameters.cognitive,
            social=self.parameters.social,
            velocity_limit=self.parameters.velocity_limit,
            rng=rng,
        )
        # A moved proposal is a separate state record. Particle construction
        # copies velocity, so parent and child never share a mutable array.
        child = Particle(
            particle_id=self._next_particle_id,
            position=moved.position,
            velocity=moved.velocity,
            personal_best_position=source.personal_best_position,
            personal_best_objectives=source.personal_best_objectives,
            personal_best_violation=source.personal_best_violation,
        )
        self._next_particle_id += 1
        return ComponentProposal(child.position, self.name, child)

    def after_evaluation(self, proposal, architecture, objectives, violation):
        if not isinstance(proposal.state, Particle):
            raise ValueError("MOPSO proposal is missing its particle state")
        particle = update_personal_best(
            proposal.state, architecture, objectives, violation
        )
        return ComponentProposal(architecture, self.name, particle)

    def state_for_nsga2(self, architecture, objectives, violation):
        particle = initialize_particle(
            architecture,
            objectives,
            violation,
            particle_id=self._next_particle_id,
            velocity_limit=self.parameters.velocity_limit,
        )
        self._next_particle_id += 1
        return particle

    def set_survivors(self, states) -> None:
        particles = list(states)
        if any(not isinstance(particle, Particle) for particle in particles):
            raise ValueError("every surviving MOPSO row must retain a Particle")
        ids = [particle.particle_id for particle in particles]
        if len(ids) != len(set(ids)):
            raise ValueError("surviving MOPSO particle IDs must be unique")
        self.particles = particles


class RandInjectProposalComponent:
    """Uniform random NAS-Bench-201 proposal source."""

    name = "randinject"

    def begin_generation(
        self, population, objectives, violations, count, rng, *, cdp_enabled
    ) -> None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self._remaining = _validate_count(count)

    def propose(self, population, objectives, violations, rng) -> ComponentProposal:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        if getattr(self, "_remaining", 0) <= 0:
            raise RuntimeError("RandInject proposal count was not prepared for this generation")
        self._remaining -= 1
        architecture = as_arch(rng.integers(0, N_OPS, size=N_EDGES, dtype=np.int64))
        return ComponentProposal(architecture, self.name)

    def after_evaluation(self, proposal, architecture, objectives, violation):
        return proposal

    def state_for_nsga2(self, architecture, objectives, violation):
        return None

    def set_survivors(self, states) -> None:
        return None


__all__ = [
    "ComponentProposal",
    "ProposalComponent",
    "component_proposal_count",
    "MOACOProposalComponent",
    "MOPSOProposalComponent",
    "RandInjectProposalComponent",
]
