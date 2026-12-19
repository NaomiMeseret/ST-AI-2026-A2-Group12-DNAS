"""NSGA-II search loop for NAS-Bench-201 architectures.

Switches (all in the config, all default to the main method):
    repair_enabled   connectivity repair of infeasible offspring (default False
                     here; the NSGA-II-Repair configs set it True).
    mutation_enabled variant "mutation_off" turns mutation off.
    pc               variant "crossover_off" sets pc = 0, so the two parents are
                     passed on unchanged (the pc draw is still made, so random
                     streams stay aligned with the main run).
    cache_enabled    variant "cache_off": duplicates are re-evaluated; the budget
                     is then 1,000 benchmark CALLS, not unique architectures.
Every proposal goes through src.proposal.process_proposal.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.representation import (
    Arch,
    as_arch,
    indices_to_population,
    initial_population,
    is_valid,
    population_hash,
    population_to_indices,
)
from src.operators import crossover, mutate
from src.proposal import (
    ProposalCounters, Status, budget_used, n_calls, process_proposal, validate_cache_mode,
)
from src.runlog import EvaluationHistory, revision
from src.selection.environmental_selection import environmental_selection
from src.selection.non_dominated_sort import fast_non_dominated_sort
from src.selection.parent_selection import tournament_select
from src.selection.ranking import rank_and_crowding


_DEFAULTS = {
    "variant": "main",
    "mu": 40,
    "lam": 40,
    "max_generations": 24,
    "max_unique": 1000,
    "max_proposals": 10000,
    "pc": 0.9,
    "pm": 1 / 6,
    "mutation_enabled": True,
    "genotype_aware_selection": False,
    "repair_enabled": False,
    "cache_enabled": True,
}

VARIANTS = ("main", "mutation_off", "crossover_off", "cache_off", "no_repair", "diversity")


def _validated_config(config: Mapping) -> dict:
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    values = {**_DEFAULTS, **config}
    if "seed" not in values:
        raise ValueError("config must include seed")
    seed = values["seed"]
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if values["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    for flag in ("mutation_enabled", "genotype_aware_selection", "repair_enabled", "cache_enabled"):
        if not isinstance(values[flag], (bool, np.bool_)):
            raise ValueError(f"{flag} must be a boolean")
        values[flag] = bool(values[flag])
    variant = values["variant"]
    if values["mutation_enabled"] != (variant != "mutation_off"):
        raise ValueError("mutation_enabled must match the selected variant")
    if values["cache_enabled"] != (variant != "cache_off"):
        raise ValueError("cache_enabled must match the selected variant")
    if variant == "no_repair" and values["repair_enabled"]:
        raise ValueError("variant 'no_repair' requires repair_enabled = False")
    if variant == "diversity" and not values["genotype_aware_selection"]:
        raise ValueError("variant 'diversity' requires genotype_aware_selection = True")

    for name in ("mu", "lam", "max_generations", "max_unique", "max_proposals"):
        value = values[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
        if value < (0 if name == "max_generations" else 1):
            raise ValueError(f"{name} is out of range")
        values[name] = int(value)
    if values["mu"] < 2:
        raise ValueError("mu must be at least 2 for binary tournament selection")
    if values["max_unique"] < values["mu"]:
        raise ValueError("max_unique must be at least mu")
    if values["max_proposals"] < values["mu"]:
        raise ValueError("max_proposals must be at least mu")
    for name in ("pc", "pm"):
        value = values[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a number in [0, 1]")
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a number in [0, 1]")
        values[name] = float(value)
    if variant == "crossover_off" and values["pc"] != 0.0:
        raise ValueError("variant 'crossover_off' requires pc = 0")
    return values


_revision = revision  # kept for older callers and tests


def _population_diversity(population_indices: np.ndarray) -> dict[str, float | list[float]]:
    """Calculate genotype diversity from the existing base-5 architecture indices."""
    codes = indices_to_population(population_indices)
    codes = np.unique(codes, axis=0)
    n_architectures = len(codes)

    if n_architectures < 2:
        mean_pairwise = 0.0
        mean_nearest = 0.0
    else:
        distances = np.count_nonzero(
            codes[:, None, :] != codes[None, :, :], axis=2
        ) / 6.0
        pair_rows, pair_columns = np.triu_indices(n_architectures, k=1)
        mean_pairwise = float(np.mean(distances[pair_rows, pair_columns]))
        np.fill_diagonal(distances, np.inf)
        mean_nearest = float(np.min(distances, axis=1).mean())

    entropies = []
    for position in range(6):
        if n_architectures == 0:
            entropies.append(0.0)
            continue
        probabilities = np.bincount(codes[:, position], minlength=5) / n_architectures
        probabilities = probabilities[probabilities > 0]
        entropy = -np.sum(probabilities * np.log(probabilities)) / np.log(5.0)
        entropies.append(float(entropy))

    return {
        "mean_pairwise_hamming": mean_pairwise,
        "mean_nearest_neighbor_hamming": mean_nearest,
        "operation_entropy": entropies,
    }


def _generation_record(
    population: np.ndarray,
    objectives: np.ndarray,
    evaluator,
    generation: int,
    n_proposals: int,
    counters: ProposalCounters,
    safeguard_hit: bool,
    genotype_aware_selection: bool,
    genotype_selection_changes: int,
) -> dict:
    fronts = fast_non_dominated_sort(objectives)
    front = fronts[0] if fronts else np.empty(0, dtype=np.int64)
    architectures = [as_arch(row) for row in population]
    population_indices = population_to_indices(population)
    diversity = _population_diversity(population_indices)
    return {
        "generation": generation,
        "n_unique": int(evaluator.n_unique()),
        "n_calls": n_calls(evaluator),
        "n_proposals": n_proposals,
        **counters.as_dict(),
        "population": [int(i) for i in population_indices],
        "population_F": objectives.tolist(),
        "population_n_trials": [int(evaluator.n_trials(x)) for x in architectures],
        "front": [int(i) for i in front],
        "front_F": objectives[front].tolist(),
        "safeguard_hit": safeguard_hit,
        "genotype_aware_selection": genotype_aware_selection,
        "genotype_selection_changes": genotype_selection_changes,
        **diversity,
    }


def run_nsga2(config: dict, evaluator, rngs, logger) -> dict:
    """Run NSGA-II and return the final population, objectives, and stop data."""
    cfg = _validated_config(config)
    if not all(hasattr(evaluator, name) for name in ("evaluate", "is_cached", "n_unique", "n_trials")):
        raise TypeError("evaluator does not implement the required interface")
    validate_cache_mode(evaluator, cfg["cache_enabled"])
    if not cfg["cache_enabled"] and not callable(getattr(evaluator, "n_calls", None)):
        raise TypeError("cache-off runs need an evaluator with n_calls()")
    if evaluator.n_unique() != 0:
        raise ValueError("run_nsga2 requires an evaluator with no prior evaluations")
    if not all(hasattr(rngs, name) for name in ("init", "variation", "selection")):
        raise TypeError("rngs must provide init, variation, and selection generators")
    if not hasattr(logger, "log") or not callable(logger.log):
        raise TypeError("logger must provide log(record_dict)")

    if cfg["repair_enabled"] and getattr(rngs, "repair", None) is None:
        raise TypeError("repair_enabled requires rngs.repair (use make_rngs)")
    cache_enabled = bool(cfg["cache_enabled"])
    max_stop = "max_unique" if cache_enabled else "max_calls"

    revision = _revision()
    counters = ProposalCounters()
    history = EvaluationHistory()
    # The initial population is shared by every run of a seed and is NOT repaired,
    # so repair-on and repair-off runs start from the same 40 architectures.
    population = initial_population(rngs.init, cfg["mu"])
    objectives = np.empty((cfg["mu"], 2), dtype=np.float64)
    for row, encoding in enumerate(population):
        arch: Arch = as_arch(encoding)
        if not is_valid(arch):
            raise RuntimeError("initial_population returned an invalid architecture")
        objectives[row] = evaluator.evaluate(arch)
        history.add(arch, objectives[row])

    initial_indices = [int(i) for i in population_to_indices(population)]
    logger.log({
        "seed": int(cfg["seed"]),
        "variant": cfg["variant"],
        "config": dict(cfg),
        "genotype_aware_selection": bool(cfg["genotype_aware_selection"]),
        "commit": revision,
        "tested_commit": revision,
        "initial_population": initial_indices,
        "initial_population_hash": population_hash(population),
    })

    n_proposals = cfg["mu"]
    generations_completed = 0
    first = _generation_record(
        population, objectives, evaluator, 0, n_proposals,
        counters, False, bool(cfg["genotype_aware_selection"]), 0,
    )
    logger.log(first)

    stopped_by = None
    safeguard_hit = False
    genotype_selection_changes_total = 0
    if budget_used(evaluator, cache_enabled) >= cfg["max_unique"]:
        stopped_by = max_stop
    elif cfg["max_generations"] == 0:
        stopped_by = "max_generations"

    while stopped_by is None:
        accepted: list[Arch] = []
        accepted_objectives: list[tuple[float, float]] = []
        generation_safeguard = n_proposals >= cfg["max_proposals"]
        if generation_safeguard:
            stopped_by = "safeguard"
            safeguard_hit = True
        else:
            rank, crowd = rank_and_crowding(objectives)
            parent_indices = tournament_select(rank, crowd, cfg["lam"], rngs.selection)
        pending_children: list[Arch] = []
        parent_pair = 0

        while len(accepted) < cfg["lam"] and not generation_safeguard:
            if budget_used(evaluator, cache_enabled) >= cfg["max_unique"]:
                stopped_by = max_stop
                break
            if n_proposals >= cfg["max_proposals"]:
                stopped_by = "safeguard"
                safeguard_hit = generation_safeguard = True
                break

            if not pending_children:
                pair_start = (parent_pair * 2) % len(parent_indices)
                mate_position = (pair_start + 1) % len(parent_indices)
                p1 = as_arch(population[parent_indices[pair_start]])
                p2 = as_arch(population[parent_indices[mate_position]])
                pending_children.extend(crossover(p1, p2, rngs.variation, pc=cfg["pc"]))
                parent_pair += 1

            child = pending_children.pop(0)
            child = mutate(child, rngs.variation, pm=cfg["pm"], enabled=bool(cfg["mutation_enabled"]))
            n_proposals += 1

            outcome = process_proposal(
                child, evaluator, counters,
                repair_enabled=bool(cfg["repair_enabled"]),
                cache_enabled=cache_enabled,
                repair_rng=rngs.repair,
            )
            if outcome.status is not Status.EVALUATED:
                continue
            history.add(outcome.arch, outcome.objectives)
            accepted.append(outcome.arch)
            accepted_objectives.append(outcome.objectives)

        if accepted:
            offspring = np.asarray(accepted, dtype=np.int64)
            offspring_objectives = np.asarray(accepted_objectives, dtype=np.float64)
            combined_population = np.vstack((population, offspring))
            combined_objectives = np.vstack((objectives, offspring_objectives))
        else:
            combined_population = population
            combined_objectives = objectives

        selection_diagnostics: dict[str, int] = {}
        survivors = environmental_selection(
            combined_objectives,
            cfg["mu"],
            X=combined_population,
            genotype_aware=bool(cfg["genotype_aware_selection"]),
            diagnostics=selection_diagnostics,
        )
        generation_genotype_changes = selection_diagnostics["genotype_selection_changes"]
        genotype_selection_changes_total += generation_genotype_changes
        population = combined_population[survivors]
        objectives = combined_objectives[survivors]

        generation = generations_completed + 1
        if not generation_safeguard:
            generations_completed += 1
        logger.log(_generation_record(
            population, objectives, evaluator, generation, n_proposals,
            counters, generation_safeguard,
            bool(cfg["genotype_aware_selection"]), generation_genotype_changes,
        ))

        if generation_safeguard:
            break
        if budget_used(evaluator, cache_enabled) >= cfg["max_unique"]:
            stopped_by = max_stop
        elif generations_completed >= cfg["max_generations"]:
            stopped_by = "max_generations"
        elif n_proposals >= cfg["max_proposals"]:
            stopped_by = "safeguard"

    if stopped_by is None:
        stopped_by = "max_generations"
    logger.log({
        "achieved_unique": int(evaluator.n_unique()),
        "stopped_by": stopped_by,
        "total_proposals": n_proposals,
        "n_calls": n_calls(evaluator),
        **counters.as_dict(),
        "genotype_selection_changes": genotype_selection_changes_total,
        "history": history.as_dict(),
    })
    return {
        "population": population,
        "objectives": objectives,
        "achieved_unique": int(evaluator.n_unique()),
        "stopped_by": stopped_by,
        "total_proposals": n_proposals,
        "n_calls": n_calls(evaluator),
        **counters.as_dict(),
        "history": history.as_dict(),
        "genotype_selection_changes": genotype_selection_changes_total,
        "generations_completed": generations_completed,
        "safeguard_hit": safeguard_hit,
    }
