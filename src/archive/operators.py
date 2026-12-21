"""Hash-aware operators.

With hash_dedup OFF every function here defers to the Phase 2 operator and draws exactly
the same random numbers. Hashing itself draws none.

MutateActiveEdge (hash_dedup ON). An edge is ACTIVE if it survives pruning in the
canonical form of x (non-zero and on a path 0 -> 3). Mutating any other edge cannot change
the class, so only active edges are mutated. If x has no active edge (the no-path class)
all six edges are eligible. One attempt:
  1. each eligible edge is selected with probability pm; if none is selected, one is
     chosen uniformly (so an attempt always changes something);
  2. a selected edge is reset to a code drawn uniformly from the other four codes;
  3. the child is accepted if its class is not archived.
At most `attempt_limit` attempts are made; every attempt is a raw proposal in the log
(`attempts`). If all fail, the failure is logged and the fallback draws one unseen
class uniformly and returns its representative. If every class is archived the fallback
raises AllClassesEvaluated and the run stops early.
Random draws: variation stream only, per attempt: pm-mask (one uniform per eligible
edge), then [one integer if the mask was empty], then one integer per selected edge.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from src.hashing.canonical import _class_table, canonical_form
from src.hashing import canonical_hash
from src.operators.mutation import mutate
from src.representation import (
    N_EDGES, N_OPS, SPACE_SIZE, Arch, as_arch, from_index, initial_population,
)


class AllClassesEvaluated(RuntimeError):
    """No unseen class is left; the run must stop early (and log it)."""


@dataclass(frozen=True)
class MutationOutcome:
    arch: Arch
    attempts: int
    failed: bool          # attempt limit reached without an unseen class
    fallback: bool        # arch came from the random unseen-class fallback


def active_edges(x) -> tuple[int, ...]:
    """Edge positions (0..5) that survive pruning in the canonical form of x."""
    arch = as_arch(x)
    form = canonical_form(arch)
    if form == ("no-path",):
        return ()
    edges = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    # Survival test independent of relabelling: edge k is active iff it is non-zero,
    # its tail is reachable from 0 and node 3 is reachable from its head, via non-zero edges.
    nz = [k for k in range(N_EDGES) if arch[k] != 0]
    def reach_from(start):
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for k in nz:
                if edges[k][0] == u and edges[k][1] not in seen:
                    seen.add(edges[k][1]); stack.append(edges[k][1])
        return seen

    def reach_to_output():
        seen, stack = {3}, [3]
        while stack:
            v = stack.pop()
            for k in nz:
                if edges[k][1] == v and edges[k][0] not in seen:
                    seen.add(edges[k][0]); stack.append(edges[k][0])
        return seen

    fwd = reach_from(0)
    to_output = reach_to_output()
    return tuple(k for k in nz if edges[k][0] in fwd and edges[k][1] in to_output)


def unseen_class_fallback(archived_classes, rng: np.random.Generator) -> Arch:
    # The class table is keyed by full canonical forms, not shortened digests.
    unseen = [representative for representative in _class_table().values()
              if canonical_hash(representative) not in archived_classes]
    if not unseen:
        raise AllClassesEvaluated("every canonical class is already archived")
    return tuple(unseen[int(rng.integers(len(unseen)))])


def mutate_active_edge(x, rng: np.random.Generator, archive, *, pm: float = 1 / 6,
                       attempt_limit: int = 10) -> MutationOutcome:
    """`archive` needs class_archived(x) and log_failed_mutation(**info) (ClassBudgetWrapper)."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not 0.0 <= pm <= 1.0:
        raise ValueError("pm must be in [0, 1]")
    if not isinstance(attempt_limit, int) or attempt_limit < 1:
        raise ValueError("attempt_limit must be a positive integer")
    parent = as_arch(x)
    eligible = active_edges(parent) or tuple(range(N_EDGES))
    for attempt in range(1, attempt_limit + 1):
        mask = rng.random(len(eligible)) < pm
        chosen = [eligible[i] for i in np.flatnonzero(mask)]
        if not chosen:
            chosen = [eligible[int(rng.integers(len(eligible)))]]
        child = list(parent)
        for k in chosen:
            new = int(rng.integers(0, N_OPS - 1))
            child[k] = new + 1 if new >= child[k] else new
        child = tuple(child)
        note_attempt = getattr(archive, "record_mutation_attempt", None)
        already_archived = (
            note_attempt(child) if callable(note_attempt)
            else archive.class_archived(child)
        )
        if not already_archived:
            return MutationOutcome(child, attempt, False, False)
    fallback = unseen_class_fallback(archive.archived_classes(), rng)
    archive.log_failed_mutation(parent=parent, attempts=attempt_limit, fallback=fallback)
    return MutationOutcome(fallback, attempt_limit, True, True)


def mutate_child(x, rng, *, hash_dedup: bool, archive=None, pm: float = 1 / 6,
                 enabled: bool = True, attempt_limit: int = 10) -> Arch:
    """Phase 2 mutation when hash_dedup is off (same output, same draws);
    MutateActiveEdge when on. Repair is applied afterwards by process_proposal."""
    if not hash_dedup:
        return mutate(x, rng, pm=pm, enabled=enabled)
    if not enabled:
        return as_arch(x)
    if archive is None:
        raise ValueError("hash_dedup requires the archive (ClassBudgetWrapper)")
    return mutate_active_edge(x, rng, archive, pm=pm, attempt_limit=attempt_limit).arch


def initial_population_classes(rng: np.random.Generator, n: int = 40, *,
                               hash_dedup: bool = False) -> np.ndarray:
    """Phase 2 population when off (identical draws). When on: n encodings from n distinct
    classes, taken in order from one uniform permutation of all 15,625 indices (one
    rng.permutation call); each class keeps the first encoding the permutation reaches."""
    if not hash_dedup:
        return initial_population(rng, n)
    from src.hashing import canonical_hash
    if not isinstance(n, int) or not 1 <= n <= len(_class_table()):
        raise ValueError("n must be between 1 and the number of classes")
    seen, rows = set(), []
    for i in rng.permutation(SPACE_SIZE):
        arch = from_index(int(i))
        h = canonical_hash(arch)
        if h not in seen:
            seen.add(h); rows.append(arch)
            if len(rows) == n:
                break
    return np.array(rows, dtype=int)
