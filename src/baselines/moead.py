"""MOEA/D baseline for NAS-Bench-201 (Tchebycheff decomposition).

Settings follow docs/protocol.md:
  - 40 evenly spaced weight vectors for the two objectives,
  - Tchebycheff aggregation on objectives scaled online,
  - neighbourhood size 5,
  - the project's own crossover, mutation and (when available) repair,
  - the same unique-evaluation budget (or call budget with cache off) and
    10,000-proposal safeguard as NSGA-II.

The algorithm never reads the exact Pareto front or any benchmark-wide bound.
The ideal point and the scaling range are updated online from the
architectures evaluated so far in the run.

Every proposal goes through ``src.proposal.process_proposal``. Callers may
pass an adapter when they need to share counters with the experiment runner.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from src.operators import crossover, mutate
from src.proposal import (
    ProposalCounters,
    Status,
    budget_used,
    n_calls,
    process_proposal as shared_process_proposal,
    validate_cache_mode,
)
from src.representation import (
    Arch,
    as_arch,
    initial_population,
    population_hash,
    population_to_indices,
)
from .common import class_budget_adapter, evaluated_architecture, phase3_class_budget


_DEFAULTS = {
    "variant": "moead",
    "n_weights": 40,
    "neighbourhood": 5,
    "max_generations": 24,
    "max_unique": 1000,
    "max_proposals": 10000,
    "repair_enabled": True,
    "cache_enabled": True,
    "pc": 0.9,
    "pm": 1 / 6,
}

# Smallest weight used in the Tchebycheff function, so that the two
# boundary subproblems still respond to the second objective.
WEIGHT_FLOOR = 1e-6


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def validated_config(config: Mapping) -> dict:
    """Return the configuration with defaults filled in, or raise ValueError."""
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    values = {**_DEFAULTS, **config}
    if "seed" not in values:
        raise ValueError("config must include seed")
    seed = values["seed"]
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    for name in ("n_weights", "neighbourhood", "max_generations", "max_unique", "max_proposals"):
        value = values[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
        values[name] = int(value)
    if values["n_weights"] < 2:
        raise ValueError("n_weights must be at least 2")
    if not 2 <= values["neighbourhood"] <= values["n_weights"]:
        raise ValueError("neighbourhood must be between 2 and n_weights")
    if values["max_generations"] < 0:
        raise ValueError("max_generations must be non-negative")
    if values["max_unique"] < values["n_weights"]:
        raise ValueError("max_unique must be at least n_weights")
    if values["max_proposals"] < values["n_weights"]:
        raise ValueError("max_proposals must be at least n_weights")
    for flag in ("repair_enabled", "cache_enabled"):
        if not isinstance(values[flag], (bool, np.bool_)):
            raise ValueError(f"{flag} must be a boolean")
        values[flag] = bool(values[flag])
    for name in ("pc", "pm"):
        value = values[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a number in [0, 1]")
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a number in [0, 1]")
        values[name] = float(value)
    return values


# --------------------------------------------------------------------------
# Decomposition helpers
# --------------------------------------------------------------------------
def weight_vectors(n: int) -> np.ndarray:
    """n evenly spaced weight vectors (w, 1 - w) for two objectives, w from 0 to 1."""
    if n < 2:
        raise ValueError("n must be at least 2")
    w = np.linspace(0.0, 1.0, n)
    return np.column_stack((w, 1.0 - w))


def neighbourhoods(weights: np.ndarray, size: int) -> np.ndarray:
    """Indices of the `size` closest weight vectors (Euclidean) for each subproblem.

    Each subproblem is its own first neighbour. Ties are broken by index so
    the result is deterministic.
    """
    diff = weights[:, None, :] - weights[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    order = np.lexsort((np.broadcast_to(np.arange(len(weights)), dist.shape), dist), axis=1)
    return order[:, :size]


def scale(f: np.ndarray, ideal: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Scale objectives to [0, 1] with the online ideal point and upper bound."""
    span = np.where(upper - ideal > 0, upper - ideal, 1.0)
    return (np.asarray(f, dtype=np.float64) - ideal) / span


def tchebycheff(f_scaled: np.ndarray, weight: np.ndarray) -> float:
    """g(f | w, z*) = max_m max(w_m, floor) * |f_m - z*_m|, with z* = 0 after scaling."""
    w = np.maximum(np.asarray(weight, dtype=np.float64), WEIGHT_FLOOR)
    return float(np.max(w * np.abs(np.asarray(f_scaled, dtype=np.float64))))


# --------------------------------------------------------------------------
# Proposal processing
# --------------------------------------------------------------------------
def process_proposal(child, evaluator, *, cache_enabled: bool = True) -> tuple[str, Arch | None]:
    """Compatibility wrapper for the shared feasibility and cache rules.

    Repair is off because this legacy helper has no repair-stream argument.
    The run loop uses the full shared processor, including configured repair.
    """
    counters = ProposalCounters()
    result = shared_process_proposal(
        child, evaluator, counters, repair_enabled=False, cache_enabled=cache_enabled
    )
    if result.status is Status.EVALUATED:
        return "accepted", result.arch
    return result.status.value, None


def _revision() -> str:
    from src.search import _revision as search_revision

    return search_revision()


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def run_moead(
    config: dict,
    evaluator,
    rngs,
    logger,
    process_fn: Callable | None = None,
    *, spec=None, space=None,
) -> dict:
    """Run MOEA/D and return the final population, objectives and stop data.

    ``rngs`` must provide ``init`` (initial population, shared with NSGA-II),
    ``variation`` (crossover and mutation) and ``selection`` (mate choice and
    subproblem order). ``process_fn(child, evaluator)`` must return
    (status, arch) like ``process_proposal``; statuses other than
    "accepted", "invalid" and "duplicate" are counted as rejected.
    """
    if spec is not None and spec.name != "nasbench201":
        raise ValueError("MOEA/D is currently supported only for NAS-Bench-201")
    if space is not None and (spec is not None or process_fn is not None):
        raise ValueError("graph space cannot be combined with spec or a custom process_fn")
    cfg = validated_config(config)
    class_budget = phase3_class_budget(cfg)
    if space is not None and (not class_budget or not cfg["cache_enabled"]):
        raise ValueError("graph MOEA/D requires cached canonical-class accounting")
    if class_budget:
        evaluator = class_budget_adapter(evaluator, cfg, spec=spec, space=space)
    if not all(hasattr(evaluator, name) for name in ("evaluate", "is_cached", "n_unique")):
        raise TypeError("evaluator does not implement the required interface")
    validate_cache_mode(evaluator, cfg["cache_enabled"])
    if not cfg["cache_enabled"] and not callable(getattr(evaluator, "n_calls", None)):
        raise TypeError("cache-off runs need an evaluator with n_calls()")
    if evaluator.n_unique() != 0:
        raise ValueError("run_moead requires an evaluator with no prior evaluations")
    if not all(hasattr(rngs, name) for name in ("init", "variation", "selection")):
        raise TypeError("rngs must provide init, variation, and selection generators")
    if cfg["repair_enabled"] and not isinstance(getattr(rngs, "repair", None), np.random.Generator):
        raise TypeError("repair_enabled requires rngs.repair (use make_rngs)")
    if not hasattr(logger, "log") or not callable(logger.log):
        raise TypeError("logger must provide log(record_dict)")
    counters = ProposalCounters()
    if process_fn is None:
        from src.baselines.moead_shared import shared_process_fn

        process = shared_process_fn(
            repair_enabled=cfg["repair_enabled"],
            cache_enabled=cfg["cache_enabled"],
            repair_rng=getattr(rngs, "repair", None),
            counters=counters,
            reuse_cached=class_budget,
            space=space,
        )
        counters_in_final = True
    else:
        if class_budget and not getattr(process_fn, "reuse_cached", False):
            raise ValueError("Phase 3 MOEA/D requires a cache-reusing shared process function")
        process = process_fn
        counters_in_final = getattr(process_fn, "counters", None)

    n = cfg["n_weights"]
    weights = weight_vectors(n)
    neighbours = neighbourhoods(weights, cfg["neighbourhood"])

    # Same initial population as NSGA-II for the same seed (init stream only).
    population = space.initialize(rngs.init, n) if space is not None else initial_population(rngs.init, n)
    objectives = np.empty((n, 2), dtype=np.float64)
    history: list[tuple[Arch, float, float]] = []
    for row, encoding in enumerate(population):
        arch = encoding if space is not None else as_arch(encoding)
        calls_before = n_calls(evaluator)
        objectives[row] = evaluator.evaluate(arch)
        if n_calls(evaluator) > calls_before:
            history.append((evaluated_architecture(evaluator, arch) if class_budget else arch,
                            float(objectives[row, 0]), float(objectives[row, 1])))
    ideal = objectives.min(axis=0).copy()
    upper = objectives.max(axis=0).copy()

    revision = _revision()
    logger.log({
        "seed": int(cfg["seed"]),
        "variant": cfg["variant"],
        "method": "moead",
        "config": dict(cfg),
        "commit": revision,
        "tested_commit": revision,
        "initial_population": ([space.describe(g) for g in population] if space is not None
                               else [int(i) for i in population_to_indices(population)]),
        **({} if space is not None else {"initial_population_hash": population_hash(population)}),
    })

    n_proposals = n
    n_invalid = 0
    n_duplicates = 0
    n_rejected_other = 0
    n_replacements = 0
    generations_completed = 0
    logger.log(_record(0, population, objectives, evaluator, n_proposals,
                       n_invalid, n_duplicates, 0, ideal, upper, False, space=space))

    stopped_by = None
    if budget_used(evaluator, cfg["cache_enabled"]) >= cfg["max_unique"]:
        stopped_by = "max_unique" if cfg["cache_enabled"] else "max_calls"
    elif not class_budget and cfg["max_generations"] == 0:
        stopped_by = "max_generations"

    while stopped_by is None:
        generation_replacements = 0
        safeguard = False
        updated = 0  # subproblems that received an evaluated child this generation
        order = rngs.selection.permutation(n)
        for i in order:
            # Keep proposing for subproblem i until one is accepted or a limit is hit.
            accepted_arch = None
            while accepted_arch is None:
                if budget_used(evaluator, cfg["cache_enabled"]) >= cfg["max_unique"]:
                    stopped_by = "max_unique" if cfg["cache_enabled"] else "max_calls"
                    break
                if n_proposals >= cfg["max_proposals"]:
                    stopped_by = "safeguard"
                    safeguard = True
                    break
                k, l = rngs.selection.choice(neighbours[i], size=2, replace=False)
                if space is not None:
                    c1, _ = space.crossover(population[k], population[l], rngs.variation, cfg["pc"])
                    child = space.mutate(c1, rngs.variation, cfg["pm"], True)
                else:
                    c1, _ = crossover(as_arch(population[k]), as_arch(population[l]),
                                      rngs.variation, pc=cfg["pc"])
                    child = mutate(c1, rngs.variation, pm=cfg["pm"], enabled=True)
                n_proposals += 1
                status, arch = process(child, evaluator)
                if status == "accepted":
                    accepted_arch = arch
                elif status == "invalid":
                    n_invalid += 1
                elif status == "duplicate":
                    n_duplicates += 1
                else:
                    n_rejected_other += 1
            if accepted_arch is None:
                break

            updated += 1
            calls_before = n_calls(evaluator)
            value = np.asarray(evaluator.evaluate(accepted_arch), dtype=np.float64)
            if n_calls(evaluator) > calls_before:
                history.append((evaluated_architecture(evaluator, accepted_arch) if class_budget else accepted_arch,
                                float(value[0]), float(value[1])))
            ideal = np.minimum(ideal, value)
            upper = np.maximum(upper, value)

            # Update the neighbouring subproblems.
            y_scaled = scale(value, ideal, upper)
            for j in neighbours[i]:
                current = scale(objectives[j], ideal, upper)
                if tchebycheff(y_scaled, weights[j]) <= tchebycheff(current, weights[j]):
                    population[j] = accepted_arch if space is not None else np.asarray(accepted_arch, dtype=population.dtype)
                    objectives[j] = value
                    generation_replacements += 1

        n_replacements += generation_replacements
        # A generation counts as completed when every subproblem received a child.
        complete = updated == n
        if complete:
            generations_completed += 1
        if updated:
            logger.log(_record(generations_completed + (0 if complete else 1),
                               population, objectives, evaluator, n_proposals, n_invalid,
                               n_duplicates, generation_replacements, ideal, upper, safeguard, space=space))

        if stopped_by is None:
            if budget_used(evaluator, cfg["cache_enabled"]) >= cfg["max_unique"]:
                stopped_by = "max_unique" if cfg["cache_enabled"] else "max_calls"
            elif not class_budget and generations_completed >= cfg["max_generations"]:
                stopped_by = "max_generations"
            elif n_proposals >= cfg["max_proposals"]:
                stopped_by = "safeguard"

    final = {
        "achieved_unique": int(evaluator.n_unique()),
        "n_calls": n_calls(evaluator),
        "stopped_by": stopped_by,
        "total_proposals": n_proposals,
        "n_invalid": n_invalid,
        "n_duplicates": n_duplicates,
        "n_rejected_other": n_rejected_other,
        "n_replacements": n_replacements,
        "generations_completed": generations_completed,
        "history": history,
    }
    if counters_in_final is True:
        final.update(counters.as_dict())
    elif counters_in_final is not False and counters_in_final is not None:
        final.update(counters_in_final.as_dict())
    archive_counters = getattr(evaluator, "counters", None)
    if callable(archive_counters):
        check = getattr(evaluator, "check_identities", None)
        if callable(check):
            check()
        final["archive"] = archive_counters()
    if space is not None:
        graph_history = space.history()
        for arch, f1, f2 in history:
            graph_history.add(arch, (f1, f2))
        final["history"] = graph_history.as_dict()
    logger.log(dict(final))
    return {
        **final,
        "population": population,
        "objectives": objectives,
        "history": final["history"],
        "ideal_point": ideal,
        "weights": weights,
        "neighbours": neighbours,
    }


def _record(generation, population, objectives, evaluator, n_proposals, n_invalid,
            n_duplicates, replacements, ideal, upper, safeguard, *, space=None) -> dict:
    return {
        "generation": int(generation),
        "n_unique": int(evaluator.n_unique()),
        "n_calls": n_calls(evaluator),
        "n_proposals": int(n_proposals),
        "n_invalid": int(n_invalid),
        "n_duplicates": int(n_duplicates),
        "population": ([space.describe(g) for g in population] if space is not None
                       else [int(i) for i in population_to_indices(population)]),
        "population_F": [[float(a), float(b)] for a, b in objectives],
        "replacements": int(replacements),
        "ideal_point": [float(v) for v in ideal],
        "scaling_upper": [float(v) for v in upper],
        "safeguard_hit": bool(safeguard),
    }
