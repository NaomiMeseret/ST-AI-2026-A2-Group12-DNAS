"""The ONE proposal-processing function shared by every search method.

NSGA-II (all variants), Random Search, REA, MOEA/D and ZC-Rank all send each
proposed architecture through `process_proposal`, so the budget rules cannot
drift apart between methods. The order is fixed:

    1. check validity            six codes in 0..4, otherwise INVALID
    2. check feasibility         count valid disconnected proposals
    3. repair if infeasible      only when repair is on
    4. verify feasibility        reject if still disconnected; unsuccessful
                                 enabled repair is REPAIR_FAILED
    5. check the cache           only when caching is on; a hit is DUPLICATE
    6. evaluate and record       EVALUATED

Valid  = six codes in 0..4 (all 15,625 are NAS-Bench-201 records).
Feasible = valid AND a path of non-zero edges from node 0 to node 3. This is a
rule of this study, not of NAS-Bench-201.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Callable

import numpy as np

from src.representation import Arch, as_arch, is_connected, is_valid, repair_connectivity


class Status(str, Enum):
    EVALUATED = "evaluated"
    INVALID = "invalid"
    INFEASIBLE = "infeasible"
    REPAIR_FAILED = "repair_failed"
    DUPLICATE = "duplicate"


@dataclass
class ProposalCounters:
    """Counts kept by every method. All start at 0.

    n_invalid        step 1 rejections.
    n_infeasible     valid proposals found disconnected before optional repair
                     (counted with repair on and off).
    n_repaired       proposals that repair actually changed, counted even if the
                     repaired architecture later turns out to be a duplicate.
    n_repair_failed  repaired proposals that were still infeasible; rejected.
    n_duplicates     step 4 rejections (always 0 with the cache off).
    """

    n_invalid: int = 0
    n_infeasible: int = 0
    n_repaired: int = 0
    n_repair_failed: int = 0
    n_duplicates: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class ProposalResult:
    status: Status
    arch: Arch | None = None
    objectives: tuple[float, float] | None = None
    reused: bool = False

    @property
    def evaluated(self) -> bool:
        return self.status is Status.EVALUATED


RepairFn = Callable[[Arch, np.random.Generator], Arch]


def process_proposal(
    x,
    evaluator,
    counters: ProposalCounters,
    *,
    repair_enabled: bool,
    cache_enabled: bool = True,
    repair_rng: np.random.Generator | None = None,
    repair_fn: RepairFn = repair_connectivity,
    space=None,
    spec=None,
    reuse_cached: bool = False,
) -> ProposalResult:
    """Run one proposal through steps 1-5 and update `counters`."""
    if repair_enabled and not isinstance(repair_rng, np.random.Generator):
        raise ValueError("repair_enabled requires repair_rng (the dedicated repair stream)")

    if space is not None and spec is not None:
        raise ValueError("space and spec are mutually exclusive")

    if space is not None:
        # Graph spaces may need repair before they satisfy the benchmark limits.
        arch = x
        if not space.valid(arch):
            counters.n_infeasible += 1
            if not repair_enabled:
                counters.n_invalid += 1
                return ProposalResult(Status.INVALID)
            fixed = space.repair(arch, repair_rng)
            if fixed is None or not space.valid(fixed):
                counters.n_invalid += 1
                counters.n_repair_failed += 1
                return ProposalResult(Status.REPAIR_FAILED)
            counters.n_repaired += 1
            arch = fixed
        arch = space.normalize(arch)
        if reuse_cached and not callable(getattr(evaluator, "is_archived", None)):
            raise TypeError("reuse_cached requires an evaluator with a pure is_archived query")
        if cache_enabled and reuse_cached and evaluator.is_archived(arch):
            counters.n_duplicates += 1
            value = evaluator.evaluate(arch)
            return ProposalResult(Status.EVALUATED, arch, (float(value[0]), float(value[1])), True)
        if cache_enabled and evaluator.is_cached(arch):
            counters.n_duplicates += 1
            return ProposalResult(Status.DUPLICATE, arch)
        value = evaluator.evaluate(arch)
        return ProposalResult(Status.EVALUATED, arch, (float(value[0]), float(value[1])))

    # `spec=None` is kept as the exact NB201 path for compatibility.
    valid = is_valid(x) if spec is None else spec.is_valid(x)
    if not valid:
        counters.n_invalid += 1
        return ProposalResult(Status.INVALID)
    arch = as_arch(x) if spec is None else spec.as_arch(x)

    # 2. check feasibility before optional repair
    feasible = is_connected(arch) if spec is None else spec.is_feasible(arch)
    if not feasible:
        counters.n_infeasible += 1
        if repair_enabled:
            # 3. repair if enabled
            repair = repair_fn if spec is None else spec.repair
            repaired = repair(arch, repair_rng)
            repaired_valid = repaired is not None and (is_valid(repaired) if spec is None else spec.is_valid(repaired))
            if repaired_valid:
                repaired = as_arch(repaired) if spec is None else spec.as_arch(repaired)
                changed = repaired != arch
                arch = repaired
            else:
                counters.n_repair_failed += 1
                return ProposalResult(Status.REPAIR_FAILED)

            # 4. verify repaired architecture
            still_feasible = is_connected(arch) if spec is None else spec.is_feasible(arch)
            if not still_feasible:
                counters.n_repair_failed += 1
                return ProposalResult(Status.REPAIR_FAILED)
            if changed:
                counters.n_repaired += 1
        else:
            # Repair-off disables repair, not the feasibility constraint.
            return ProposalResult(Status.INFEASIBLE)

    # 5. cache check (only when caching is on)
    if reuse_cached and not callable(getattr(evaluator, "is_archived", None)):
        raise TypeError("reuse_cached requires an evaluator with a pure is_archived query")
    if cache_enabled and reuse_cached and evaluator.is_archived(arch):
        counters.n_duplicates += 1
        value = evaluator.evaluate(arch)
        return ProposalResult(Status.EVALUATED, arch, (float(value[0]), float(value[1])), True)
    if cache_enabled and not reuse_cached and evaluator.is_cached(arch):
        counters.n_duplicates += 1
        return ProposalResult(Status.DUPLICATE, arch)

    # 6. evaluate and record
    value = evaluator.evaluate(arch)
    return ProposalResult(Status.EVALUATED, arch, (float(value[0]), float(value[1])))


def budget_used(evaluator, cache_enabled: bool = True) -> int:
    """Budget spent so far.

    Cache on  : unique architectures evaluated (evaluator.n_unique()).
    Cache off : benchmark evaluation calls (evaluator.n_calls()); the evaluator
                must count every evaluate() call when its cache is off.
    """
    if cache_enabled:
        return int(evaluator.n_unique())
    if not hasattr(evaluator, "n_calls"):
        raise TypeError("cache-off runs need an evaluator with n_calls()")
    return int(evaluator.n_calls())


def validate_cache_mode(evaluator, cache_enabled: bool) -> None:
    """Reject runs whose configured budget mode differs from the evaluator."""
    actual = getattr(evaluator, "cache_enabled", None)
    if not isinstance(actual, (bool, np.bool_)):
        raise ValueError("evaluator must expose a boolean cache_enabled mode")
    if bool(actual) != bool(cache_enabled):
        raise ValueError(
            f"cache_enabled configuration ({bool(cache_enabled)}) does not match "
            f"evaluator cache mode ({bool(actual)})"
        )


def n_calls(evaluator) -> int:
    """Benchmark calls so far; falls back to n_unique() for a cache-on evaluator."""
    fn = getattr(evaluator, "n_calls", None)
    return int(fn()) if callable(fn) else int(evaluator.n_unique())
