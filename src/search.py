"""NSGA-II search loop for NAS-Bench-201 architectures.

Switches (all in the config, all default to the main method):
    repair_enabled   connectivity repair of infeasible offspring (default True;
                     the NSGA-II-NoRepair config sets it False).
    mutation_enabled variant "mutation_off" turns mutation off.
    pc               variant "crossover_off" sets pc = 0, so the two parents are
                     passed on unchanged (the pc draw is still made, so random
                     streams stay aligned with the main run).
    cache_enabled    variant "cache_off": duplicates are re-evaluated; the budget
                     is then 1,000 benchmark CALLS, not unique architectures.
Every proposal goes through src.proposal.process_proposal.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from src.archive import (
    AllClassesEvaluated,
    BudgetExhausted,
    ClassBudgetWrapper,
    HashFlags,
    ProposalCapReached,
    initial_population_classes,
    mutate_active_edge,
)
from src.hashing import canonical_representative
from src.representation import (
    Arch,
    as_arch,
    indices_to_population,
    initial_population,
    is_valid,
    population_hash,
    population_to_indices,
    to_index,
)
from src.operators import crossover, mutate
from src.operators.moaco import (
    ant_construction_probabilities,
    initialize_pheromones,
    moaco_offspring_count,
    update_pheromones,
)
from src.operators.mopso import MOPSOParameters, Particle, initialize_particle
from src.proposal_components import (
    ComponentProposal,
    MOACOProposalComponent,
    MOPSOProposalComponent,
    RandInjectProposalComponent,
    component_proposal_count,
)
from src.proposal import (
    ProposalCounters, Status, budget_used, n_calls, process_proposal, validate_cache_mode,
)
from src.runlog import EvaluationHistory, revision
from src.selection.environmental_selection import environmental_selection
from src.selection.constrained_environmental import constrained_environmental_selection
from src.selection.constrained_selection import (
    constrained_non_dominated_sort,
    constrained_tournament_select_many,
)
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
    "repair_enabled": True,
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


def _archive_fields(evaluator) -> dict:
    counters = getattr(evaluator, "counters", None)
    if not callable(counters):
        return {}
    check = getattr(evaluator, "check_identities", None)
    if callable(check):
        check()
    return {"archive": counters()}


def run_nsga2(config: dict, evaluator, rngs, logger, *, latency_fn=None, space=None, spec=None,
              initial_population_override=None) -> dict:
    """Run NSGA-II and return the final population, objectives, and stop data."""
    if space is not None and spec is not None:
        raise ValueError("space and spec are mutually exclusive")
    if isinstance(config, Mapping) and any(
        key in config for key in (
            "hash_dedup", "class_wrapper", "cdp_enabled", "constraint_method", "moaco_enabled",
            "moaco_alpha", "moaco_beta", "moaco_tau0", "moaco_rho",
            "moaco_tau_min", "moaco_gamma", "mopso_enabled",
            "mopso_inertia", "mopso_cognitive", "mopso_social",
            "mopso_velocity_limit", "randinject_enabled",
        )
    ):
        if spec is not None and spec.name != "nasbench201":
            raise ValueError("Phase 3 NSGA-II options are currently supported only for NAS-Bench-201")
        if space is not None:
            raise ValueError("Phase 3 NSGA-II options do not support graph BenchmarkSpace")
        return _run_nsga2_phase3(
            config, evaluator, rngs, logger, latency_fn=latency_fn,
            initial_population_override=initial_population_override,
        )
    if initial_population_override is not None:
        raise ValueError("initial_population_override requires the Phase 3 search path")
    if space is None and spec is not None and spec.name != "nasbench201":
        return _run_nsga2_spec(config, evaluator, rngs, logger, spec)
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
    history = space.history() if space else EvaluationHistory()
    # The initial population is shared by every run of a seed and is NOT repaired,
    # so repair-on and repair-off runs start from the same 40 architectures.
    population = space.initialize(rngs.init, cfg["mu"]) if space else initial_population(rngs.init, cfg["mu"])
    objectives = np.empty((cfg["mu"], 2), dtype=np.float64)
    for row, encoding in enumerate(population):
        arch = encoding if space else as_arch(encoding)
        if not (space.valid(arch) if space else is_valid(arch)):
            raise RuntimeError("initial_population returned an invalid architecture")
        calls_before = n_calls(evaluator)
        objectives[row] = evaluator.evaluate(arch)
        if n_calls(evaluator) > calls_before:
            history.add(arch, objectives[row])

    initial_indices = [space.describe(x) for x in population] if space else [int(i) for i in population_to_indices(population)]
    logger.log({
        "seed": int(cfg["seed"]),
        "variant": cfg["variant"],
        "config": dict(cfg),
        "genotype_aware_selection": bool(cfg["genotype_aware_selection"]),
        "commit": revision,
        "tested_commit": revision,
        "initial_population": initial_indices,
        "initial_population_hash": None if space else population_hash(population),
    })

    n_proposals = cfg["mu"]
    generations_completed = 0
    record_fn = space.record if space else _generation_record
    first = record_fn(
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
                p1 = population[parent_indices[pair_start]]
                p2 = population[parent_indices[mate_position]]
                cross = space.crossover if space else crossover
                pending_children.extend(cross(p1, p2, rngs.variation, pc=cfg["pc"]))
                parent_pair += 1

            child = pending_children.pop(0)
            mutation = space.mutate if space else mutate
            child = mutation(child, rngs.variation, pm=cfg["pm"], enabled=bool(cfg["mutation_enabled"]))
            n_proposals += 1

            outcome = process_proposal(
                child, evaluator, counters,
                repair_enabled=bool(cfg["repair_enabled"]),
                cache_enabled=cache_enabled,
                repair_rng=rngs.repair, space=space,
            )
            if outcome.status is not Status.EVALUATED:
                continue
            history.add(outcome.arch, outcome.objectives)
            accepted.append(outcome.arch)
            accepted_objectives.append(outcome.objectives)

        if accepted:
            offspring = accepted if space else np.asarray(accepted, dtype=np.int64)
            offspring_objectives = np.asarray(accepted_objectives, dtype=np.float64)
            combined_population = list(population) + list(offspring) if space else np.vstack((population, offspring))
            combined_objectives = np.vstack((objectives, offspring_objectives))
        else:
            combined_population = population
            combined_objectives = objectives

        selection_diagnostics: dict[str, int] = {}
        survivors = environmental_selection(
            combined_objectives,
            cfg["mu"],
            X=None if space else combined_population,
            genotype_aware=bool(cfg["genotype_aware_selection"]),
            diagnostics=selection_diagnostics,
        )
        generation_genotype_changes = selection_diagnostics["genotype_selection_changes"]
        genotype_selection_changes_total += generation_genotype_changes
        population = [combined_population[int(i)] for i in survivors] if space else combined_population[survivors]
        objectives = combined_objectives[survivors]

        generation = generations_completed + 1
        if not generation_safeguard:
            generations_completed += 1
        logger.log(record_fn(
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
    final_record = {
        "achieved_unique": int(evaluator.n_unique()),
        "stopped_by": stopped_by,
        "total_proposals": n_proposals,
        "n_calls": n_calls(evaluator),
        **counters.as_dict(),
        "genotype_selection_changes": genotype_selection_changes_total,
        "history": history.as_dict(),
    }
    final_record.update(_archive_fields(evaluator))
    logger.log(final_record)
    result = {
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
    result.update(_archive_fields(evaluator))
    return result


def _run_nsga2_spec(config, evaluator, rngs, logger, spec, *,
                    method="nsga2", exploitation_enabled=False) -> dict:
    """Shared NSGA-II loop for benchmark specs with non-NB201 encodings.

    The historical NB201 path above remains untouched so its random stream and
    logs stay frozen. The generic path uses only spec callbacks and exact
    encoding identity unless a benchmark has separately verified class hashes.
    """
    cfg = _validated_config(config)
    if cfg["genotype_aware_selection"]:
        raise ValueError("genotype-aware selection is currently supported only for NAS-Bench-201")
    if not all(hasattr(evaluator, name) for name in ("evaluate", "is_cached", "n_unique", "n_trials")):
        raise TypeError("evaluator does not implement the required interface")
    validate_cache_mode(evaluator, cfg["cache_enabled"])
    if evaluator.n_unique() != 0:
        raise ValueError("run_nsga2 requires an evaluator with no prior evaluations")
    if cfg["repair_enabled"] and getattr(rngs, "repair", None) is None:
        raise TypeError("repair_enabled requires rngs.repair (use make_rngs)")

    counters, history = ProposalCounters(), EvaluationHistory(spec)
    population = np.asarray(spec.initial_population(rngs.init, cfg["mu"]), dtype=np.int64)
    if population.shape != (cfg["mu"], *spec.shape):
        raise ValueError(f"{spec.name} initial_population returned shape {population.shape}")
    objectives = np.empty((cfg["mu"], 2), dtype=np.float64)
    for i, row in enumerate(population):
        arch = spec.as_arch(row)
        calls_before = n_calls(evaluator)
        value = evaluator.evaluate(arch)
        objectives[i] = value
        if n_calls(evaluator) > calls_before:
            history.add(arch, value)

    rev = _revision()
    logger.log({"seed": int(cfg["seed"]), "variant": cfg["variant"], "benchmark": spec.name,
                "method": method, "exploitation_enabled": bool(exploitation_enabled),
                "config": dict(cfg), "commit": rev, "tested_commit": rev,
                "initial_population": [list(map(int, row)) for row in population]})
    n_proposals = cfg["mu"]
    generations = 0
    stopped_by = None
    max_stop = "max_unique" if cfg["cache_enabled"] else "max_calls"
    while stopped_by is None:
        if budget_used(evaluator, cfg["cache_enabled"]) >= cfg["max_unique"]:
            stopped_by = max_stop
            break
        if generations >= cfg["max_generations"]:
            stopped_by = "max_generations"
            break
        rank, crowd = rank_and_crowding(objectives)
        parents = tournament_select(rank, crowd, cfg["lam"], rngs.selection)
        accepted, accepted_f = [], []
        pending, pair_no = [], 0
        while len(accepted) < cfg["lam"]:
            if budget_used(evaluator, cfg["cache_enabled"]) >= cfg["max_unique"]:
                stopped_by = max_stop
                break
            if n_proposals >= cfg["max_proposals"]:
                stopped_by = "safeguard"
                break
            if not pending:
                a = (pair_no * 2) % len(parents)
                b = (a + 1) % len(parents)
                pending.extend(spec.crossover(population[parents[a]], population[parents[b]],
                                              rngs.variation, cfg["pc"]))
                pair_no += 1
            use_model = (exploitation_enabled and rngs.variation.random() < 0.25
                         and len(history) >= 2)
            if use_model:
                hist_obj = np.column_stack((history.f1, history.f2))
                front = fast_non_dominated_sort(hist_obj)[0]
                front_bits = np.asarray([spec.encode_bits(history.encoding[i]) for i in front], dtype=float)
                proposed_bits, cursor = [], 0
                for allowed in spec.codec_domains:
                    width = len(allowed)
                    weights = front_bits[:, cursor:cursor + width].sum(axis=0) + 1.0
                    weights /= weights.sum()
                    chosen = int(rngs.variation.choice(width, p=weights))
                    group = np.zeros(width, dtype=np.int8)
                    group[chosen] = 1
                    proposed_bits.extend(group)
                    cursor += width
                child = spec.decode_bits(np.asarray(proposed_bits))
            else:
                child = spec.mutate(pending.pop(0), rngs.variation, cfg["pm"],
                                    bool(cfg["mutation_enabled"]))
            n_proposals += 1
            outcome = process_proposal(child, evaluator, counters,
                repair_enabled=bool(cfg["repair_enabled"]), cache_enabled=bool(cfg["cache_enabled"]),
                repair_rng=rngs.repair, spec=spec)
            if outcome.status is Status.EVALUATED:
                history.add(outcome.arch, outcome.objectives)
                accepted.append(outcome.arch)
                accepted_f.append(outcome.objectives)
        if accepted:
            combined = np.concatenate((population, np.asarray(accepted, dtype=np.int64)), axis=0)
            combined_f = np.vstack((objectives, np.asarray(accepted_f, dtype=np.float64)))
        else:
            combined, combined_f = population, objectives
        survivors = environmental_selection(combined_f, cfg["mu"])
        population, objectives = combined[survivors], combined_f[survivors]
        generations += 1
        logger.log({"generation": generations, "benchmark": spec.name, "method": method,
                    "population": [list(map(int, row)) for row in population],
                    "n_unique": int(evaluator.n_unique()), "n_calls": n_calls(evaluator),
                    "total_proposals": n_proposals, **counters.as_dict()})
        if stopped_by is None and n_proposals >= cfg["max_proposals"]:
            stopped_by = "safeguard"
    result = {"population": population, "objectives": objectives,
              "achieved_unique": int(evaluator.n_unique()), "stopped_by": stopped_by,
              "total_proposals": n_proposals, "n_calls": n_calls(evaluator),
              **counters.as_dict(), "history": history.as_dict(),
              "method": method, "exploitation_enabled": bool(exploitation_enabled),
              "generations_completed": generations, "safeguard_hit": stopped_by == "safeguard"}
    result.update(_archive_fields(evaluator))
    logger.log(result)
    return result


def run_nsga_net_lite(config, evaluator, rngs, logger, *, spec, exploitation_enabled=True) -> dict:
    """Run the project's explicitly simplified NSGA-Net-inspired baseline.

    It keeps the common NSGA-II population, operators, proposal accounting and
    budget. With exploitation enabled, one in four proposals is sampled from a
    smoothed per-gene categorical model fitted to the evaluated nondominated
    history. It is not a reproduction of NSGA-Net's Bayesian Network method.
    """
    if spec is None:
        raise ValueError("nsga_net_lite requires an explicit BenchmarkSpec")
    if not isinstance(exploitation_enabled, bool):
        raise ValueError("exploitation_enabled must be a boolean")
    return _run_nsga2_spec(config, evaluator, rngs, logger, spec,
                           method="nsga_net_lite",
                           exploitation_enabled=exploitation_enabled)


"""Phase 3 NSGA-II-Repair loop using the existing Phase 2 operators and Naomi's CDP API.

This entry point is additive: ``run_nsga2`` remains the frozen Phase 2 path. The
new runner supports class deduplication, the shared lookup wrapper, optional
latency-cap CDP, and constrained survivor selection on mock or real latency.
"""
LatencyFn = Callable[[Arch], float]


def _violations(population: np.ndarray, latency_fn: LatencyFn | None, cap: float | None) -> np.ndarray:
    if latency_fn is None:
        return np.zeros(len(population), dtype=float)
    result = np.empty(len(population), dtype=float)
    for i, row in enumerate(population):
        try:
            latency = float(latency_fn(as_arch(row)))
        except (TypeError, ValueError) as exc:
            raise ValueError("latency_fn must return finite, non-negative latency") from exc
        if not np.isfinite(latency) or latency < 0:
            raise ValueError("latency_fn must return finite, non-negative latency")
        result[i] = max(0.0, latency - float(cap))
    return result


def _parent_indices(rank, crowd, count, rng):
    """Select CDP-aware parent indices using the shared batch tournament API."""
    return constrained_tournament_select_many(rank, crowd, count, rng)


def _select(objectives, violations, mu, constrained, architectures):
    if constrained:
        return constrained_environmental_selection(objectives, violations, mu)
    selected = environmental_selection(objectives, mu, X=architectures)
    rank, crowd = rank_and_crowding(objectives)
    return selected, rank, crowd


def _run_nsga2_phase3(
    config: Mapping,
    evaluator,
    rngs,
    logger,
    *,
    latency_fn: LatencyFn | None = None,
    initial_population_override=None,
) -> dict:
    """Run NSGA-II-Repair with optional canonical classes and latency CDP.

    ``latency_fn`` returns latency for one architecture. When ``cdp_enabled`` is
    true, ``latency_cap`` is required and violation is ``max(0, latency-cap)``.
    If class wrapping is enabled, callers may pass a base evaluator or an
    already-created matching :class:`ClassBudgetWrapper`.
    """
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    cfg = _validated_config(config)
    flags = HashFlags.from_config(dict(config))
    mutation_operator = config.get("mutation_operator", "active_edge" if flags.hash_dedup else "standard")
    if mutation_operator not in ("standard", "active_edge"):
        raise ValueError("mutation_operator must be 'standard' or 'active_edge'")
    if mutation_operator == "active_edge" and not flags.hash_dedup:
        raise ValueError("active_edge mutation requires hash_dedup=True")
    retain_proposal_encoding = config.get("retain_proposal_encoding", False)
    if not isinstance(retain_proposal_encoding, bool):
        raise ValueError("retain_proposal_encoding must be a boolean")
    cdp_enabled = config.get("cdp_enabled", False)
    if not isinstance(cdp_enabled, bool):
        raise ValueError("cdp_enabled must be a boolean")
    method = config.get("constraint_method", "cdp" if cdp_enabled else "none")
    if method not in ("none", "cdp", "static_penalty") or (method == "cdp") != cdp_enabled:
        raise ValueError("constraint_method must agree with cdp_enabled")
    cap = config.get("latency_cap")
    if method != "none":
        if latency_fn is None:
            raise ValueError(f"{method} requires latency_fn")
        if isinstance(cap, bool) or not isinstance(cap, (int, float, np.number)) or not np.isfinite(cap) or cap < 0:
            raise ValueError(f"{method} requires a finite non-negative latency_cap")
        if "constraint_method" in config and cap <= 0:
            raise ValueError("constraint_method requires a positive latency_cap")
    elif latency_fn is not None:
        raise ValueError("latency_fn is only used when cdp_enabled is true")
    if method == "static_penalty":
        from src.selection.static_penalty import penalized_objectives
        penalized_objectives(np.empty((0, 2)), np.empty(0), cap, config.get("penalty_weight"))

    def selection_values(values, violations):
        if method == "static_penalty":
            return penalized_objectives(values, violations, cap, config["penalty_weight"])
        return values

    constraint_history = []

    def record_constraint(arch, values, violation):
        if method != "none" and "constraint_method" in config:
            record = {
                "index": int(to_index(arch)), "f1": float(values[0]), "f2": float(values[1]),
                "latency": float(latency_fn(arch)), "violation": float(violation),
                "cv_norm": float(violation / cap) if cap > 0 else None,
                "feasible": bool(violation == 0),
            }
            if method == "static_penalty":
                penalized = selection_values(np.asarray([values]), np.asarray([violation]))[0]
                record.update(f1_pen=float(penalized[0]), f2_pen=float(penalized[1]))
            constraint_history.append(record)

    moaco_enabled = config.get("moaco_enabled", False)
    if not isinstance(moaco_enabled, bool):
        raise ValueError("moaco_enabled must be a boolean")
    mopso_enabled = config.get("mopso_enabled", False)
    if not isinstance(mopso_enabled, bool):
        raise ValueError("mopso_enabled must be a boolean")
    randinject_enabled = config.get("randinject_enabled", False)
    if not isinstance(randinject_enabled, bool):
        raise ValueError("randinject_enabled must be a boolean")
    enabled_components = sum((moaco_enabled, mopso_enabled, randinject_enabled))
    if enabled_components > 1:
        raise ValueError("MOACO, MOPSO, and RandInject are separate configurations")
    moaco_cfg = {
        "alpha": config.get("moaco_alpha", 1.0),
        "beta": config.get("moaco_beta", 0.0),
        "tau0": config.get("moaco_tau0", 1.0),
        "rho": config.get("moaco_rho", 0.1),
        "tau_min": config.get("moaco_tau_min", 1e-6),
        "gamma": config.get("moaco_gamma", 0.3),
    }
    if moaco_enabled:
        if not cfg["cache_enabled"]:
            raise ValueError("moaco_enabled requires cache_enabled=True")
        if moaco_cfg["gamma"] != 0.3:
            raise ValueError("moaco_gamma must be 0.3 for the approved component allocation")
        pheromone_check = initialize_pheromones(moaco_cfg["tau0"])
        if moaco_cfg["tau_min"] > moaco_cfg["tau0"]:
            raise ValueError("moaco_tau_min cannot exceed moaco_tau0")
        ant_construction_probabilities(
            pheromone_check, alpha=moaco_cfg["alpha"], beta=moaco_cfg["beta"]
        )
        update_pheromones(
            pheromone_check, (), rho=moaco_cfg["rho"], tau_min=moaco_cfg["tau_min"]
        )
        moaco_cfg["n_ant"] = moaco_offspring_count(cfg["lam"], 0.3)

    mopso_parameters = None
    if mopso_enabled:
        if not cfg["cache_enabled"]:
            raise ValueError("mopso_enabled requires cache_enabled=True")
        parameter_keys = (
            "mopso_inertia", "mopso_cognitive", "mopso_social", "mopso_velocity_limit"
        )
        missing = [name for name in parameter_keys if name not in config]
        if missing:
            raise ValueError(
                "mopso_enabled requires explicit configuration values: "
                + ", ".join(missing)
            )
        mopso_parameters = MOPSOParameters(
            inertia=config["mopso_inertia"],
            cognitive=config["mopso_cognitive"],
            social=config["mopso_social"],
            velocity_limit=config["mopso_velocity_limit"],
        )

    n_component = (
        moaco_cfg["n_ant"] if moaco_enabled
        else component_proposal_count(cfg["lam"]) if mopso_enabled or randinject_enabled
        else 0
    )

    if enabled_components and not flags.class_wrapper and isinstance(evaluator, ClassBudgetWrapper):
        raise ValueError("component evaluator must not be class-wrapped when class_wrapper=False")
    if flags.class_wrapper:
        if not cfg["cache_enabled"]:
            raise ValueError("ClassBudgetWrapper currently requires cache_enabled=True")
        representative_rule = config.get("representative_rule", "min_encoding")
        if isinstance(evaluator, ClassBudgetWrapper):
            if (evaluator.mode != flags.mode or evaluator.budget != cfg["max_unique"]
                    or evaluator.representative_rule != representative_rule):
                raise ValueError("supplied class wrapper mode/budget does not match config")
            wrapped = evaluator
        else:
            wrapped = ClassBudgetWrapper(
                evaluator, cfg["max_unique"], mode=flags.mode,
                representative_rule=representative_rule,
                max_raw_proposals=cfg["max_proposals"],
            )
        evaluator = wrapped
    elif flags.hash_dedup:
        raise ValueError("hash_dedup requires class_wrapper")

    if not all(callable(getattr(evaluator, name, None)) for name in
               ("evaluate", "is_cached", "n_unique", "n_trials")):
        raise TypeError("evaluator does not implement the required interface")
    validate_cache_mode(evaluator, cfg["cache_enabled"])
    if evaluator.n_unique() != 0:
        raise ValueError("run_nsga2_phase3 requires an empty evaluator/archive")
    if cfg["repair_enabled"] and getattr(rngs, "repair", None) is None:
        raise TypeError("repair_enabled requires rngs.repair")
    if not callable(getattr(logger, "log", None)):
        raise TypeError("logger must provide log(record_dict)")

    if initial_population_override is None:
        population = initial_population_classes(rngs.init, cfg["mu"], hash_dedup=flags.hash_dedup)
        if flags.hash_dedup:
            population = np.asarray([canonical_representative(row) for row in population], dtype=np.int64)
    else:
        population = np.asarray(initial_population_override)
        if population.shape != (cfg["mu"], 6) or not np.issubdtype(population.dtype, np.integer):
            raise ValueError(f"initial_population_override must be an integer matrix of shape ({cfg['mu']}, 6)")
        population = population.astype(np.int64, copy=True)
        if not all(is_valid(row) for row in population):
            raise ValueError("initial_population_override contains an invalid architecture")
    objectives = np.asarray([evaluator.evaluate(as_arch(row)) for row in population], dtype=float)
    violation_values = _violations(population, latency_fn if method != "none" else None, cap)
    history = EvaluationHistory()
    for row, value, violation in zip(population, objectives, violation_values):
        history.add(as_arch(row), value)
        record_constraint(as_arch(row), value, violation)

    run_revision = revision()
    component = None
    particle_states: list[Particle] | None = None
    if moaco_enabled:
        component = MOACOProposalComponent(
            alpha=moaco_cfg["alpha"], beta=moaco_cfg["beta"],
            tau0=moaco_cfg["tau0"], rho=moaco_cfg["rho"],
            tau_min=moaco_cfg["tau_min"],
        )
    elif mopso_enabled:
        assert mopso_parameters is not None
        particle_states = [
            initialize_particle(
                row, objectives[i], violation_values[i], particle_id=i,
                velocity_limit=mopso_parameters.velocity_limit,
            )
            for i, row in enumerate(population)
        ]
        component = MOPSOProposalComponent(particle_states, mopso_parameters)
    elif randinject_enabled:
        component = RandInjectProposalComponent()

    header = {
        "seed": int(cfg["seed"]), "variant": cfg["variant"],
        "config": dict(config), "commit": run_revision, "tested_commit": run_revision,
        "hash_dedup": flags.hash_dedup, "class_wrapper": flags.class_wrapper,
        "mutation_operator": mutation_operator,
        "retain_proposal_encoding": retain_proposal_encoding,
        "cdp_enabled": cdp_enabled, "latency_cap": cap,
        "component": component.name if component is not None else "none",
        "component_proposal_count": n_component,
        "nsga2_proposal_count": cfg["lam"] - n_component,
        "initial_population": [int(i) for i in population_to_indices(population)],
        "initial_population_hash": population_hash(population),
    }
    if "constraint_method" in config:
        header.update(constraint_method=method, penalty_weight=config.get("penalty_weight"))
    if moaco_enabled:
        header["moaco"] = {
            **moaco_cfg, "pheromones": component.pheromones.tolist(),
        }
    if mopso_enabled:
        header["mopso"] = {
            "inertia": mopso_parameters.inertia,
            "cognitive": mopso_parameters.cognitive,
            "social": mopso_parameters.social,
            "velocity_limit": mopso_parameters.velocity_limit,
            "particle_count": len(particle_states),
        }
    logger.log(header)

    counters = ProposalCounters()
    n_proposals = cfg["mu"]
    generations_completed = 0
    stopped_by = (
        "max_unique" if budget_used(evaluator, cfg["cache_enabled"]) >= cfg["max_unique"]
        else "max_generations" if cfg["max_generations"] == 0
        else None
    )
    archive_counts = getattr(evaluator, "counters", None)

    initial_fronts = (
        constrained_non_dominated_sort(objectives, violation_values)[0]
        if cdp_enabled else fast_non_dominated_sort(selection_values(objectives, violation_values))
    )
    initial_front = initial_fronts[0] if initial_fronts else np.empty(0, dtype=np.int64)
    initial_record = {
        "generation": 0,
        "n_unique": int(evaluator.n_unique()), "n_calls": n_calls(evaluator),
        "n_proposals": n_proposals, **counters.as_dict(),
        "population": [int(i) for i in population_to_indices(population)],
        "population_F": objectives.tolist(),
        "population_violations": violation_values.tolist(),
        "front": [int(i) for i in initial_front],
        "front_F": objectives[initial_front].tolist(),
        "cdp_enabled": cdp_enabled, "safeguard_hit": False,
    }
    if callable(archive_counts):
        initial_record["archive"] = archive_counts()
    logger.log(initial_record)

    while stopped_by is None:
        _, rank, crowd = _select(
            selection_values(objectives, violation_values), violation_values, len(population), cdp_enabled, population
        )
        nsga2_proposals = cfg["lam"] - n_component
        # Preserve the existing MOACO tournament stream; the other component
        # variants draw only the parents needed for their NSGA-II share.
        parent_draw_count = cfg["lam"] if moaco_enabled else nsga2_proposals
        if cdp_enabled:
            parent_indices = _parent_indices(rank, crowd, parent_draw_count, rngs.selection)
        else:
            parent_indices = tournament_select(rank, crowd, parent_draw_count, rngs.selection)

        if component is not None:
            component.begin_generation(
                population, objectives, violation_values, n_component,
                rngs.variation, cdp_enabled=cdp_enabled,
            )

        accepted: list[Arch] = []
        accepted_objectives: list[tuple[float, float]] = []
        accepted_violations: list[float] = []
        accepted_particle_states: list[Particle] = []
        pending: list[Arch] = []
        pair_number = 0
        stop_generation = False
        proposal_slots = 0
        moaco_proposals = 0
        mopso_proposals = 0
        randinject_proposals = 0
        other_proposals = 0
        # Encoding-budget runs fill the offspring population after rejected
        # proposals, as the ordinary NSGA-II path does. Component slots remain
        # fixed at the start of the generation; extra attempts use NSGA-II.
        while len(accepted) < cfg["lam"] and (
            component is None or n_component == 0 or not flags.class_wrapper
            or proposal_slots < cfg["lam"]
        ):
            if budget_used(evaluator, cfg["cache_enabled"]) >= cfg["max_unique"]:
                stopped_by = "max_unique"
                break
            if n_proposals >= cfg["max_proposals"]:
                stopped_by = "safeguard"
                stop_generation = True
                break

            is_component_slot = proposal_slots < n_component
            if n_component > 0:
                proposal_slots += 1
            component_proposal: ComponentProposal | None = None
            if is_component_slot:
                assert component is not None
                component_proposal = component.propose(
                    population, objectives, violation_values, rngs.variation
                )
                child = component_proposal.architecture
                if component_proposal.source == "moaco":
                    moaco_proposals += 1
                elif component_proposal.source == "mopso":
                    mopso_proposals += 1
                elif component_proposal.source == "randinject":
                    randinject_proposals += 1
                else:
                    raise ValueError(f"unknown proposal component: {component_proposal.source}")
            else:
                other_proposals += 1
                if not pending:
                    i = (pair_number * 2) % len(parent_indices)
                    j = (i + 1) % len(parent_indices)
                    pending.extend(crossover(
                        as_arch(population[parent_indices[i]]),
                        as_arch(population[parent_indices[j]]), rngs.variation, pc=cfg["pc"],
                    ))
                    pair_number += 1
                child = pending.pop(0)

            mutation_attempts = 0 if is_component_slot else 1
            fallback_proposal = 0
            if is_component_slot:
                pass
            elif mutation_operator == "active_edge" and cfg["mutation_enabled"]:
                attempt_limit = min(int(config.get("mutate_attempt_limit", 10)),
                                    cfg["max_proposals"] - n_proposals)
                if attempt_limit < 1:
                    stopped_by, stop_generation = "safeguard", True
                    break
                try:
                    outcome = mutate_active_edge(
                        child, rngs.variation, evaluator, pm=cfg["pm"],
                        attempt_limit=attempt_limit,
                    )
                except AllClassesEvaluated:
                    stopped_by, stop_generation = "all_classes_evaluated", True
                    break
                except ProposalCapReached:
                    stopped_by, stop_generation = "safeguard", True
                    break
                child = outcome.arch
                mutation_attempts = outcome.attempts
                fallback_proposal = int(outcome.fallback)
            elif not is_component_slot:
                child = mutate(child, rngs.variation, pm=cfg["pm"],
                               enabled=bool(cfg["mutation_enabled"]))

            n_proposals += (1 if is_component_slot else mutation_attempts + fallback_proposal)
            try:
                result = process_proposal(
                    child, evaluator, counters, repair_enabled=cfg["repair_enabled"],
                    cache_enabled=cfg["cache_enabled"], repair_rng=rngs.repair,
                )
            except BudgetExhausted:
                stopped_by = "max_unique"
                stop_generation = True
                break
            except ProposalCapReached:
                stopped_by = "safeguard"
                stop_generation = True
                break
            if result.status is not Status.EVALUATED:
                discard = getattr(evaluator, "discard_precounted_proposal", None)
                if callable(discard) and result.status not in (Status.DUPLICATE,):
                    discard()
                continue
            accepted_arch = (
                canonical_representative(result.arch)
                if flags.hash_dedup and not retain_proposal_encoding else result.arch
            )
            accepted_violation = _violations(
                np.asarray([accepted_arch]), latency_fn if method != "none" else None, cap
            )[0]
            accepted.append(accepted_arch)
            accepted_objectives.append(result.objectives)
            accepted_violations.append(accepted_violation)
            history.add(result.arch, result.objectives)
            record_constraint(result.arch, result.objectives, accepted_violation)
            if mopso_enabled:
                if component_proposal is not None:
                    accepted_proposal = component.after_evaluation(
                        component_proposal, accepted_arch, result.objectives,
                        accepted_violation,
                    )
                    accepted_particle_states.append(accepted_proposal.state)
                else:
                    accepted_particle_states.append(component.state_for_nsga2(
                        accepted_arch, result.objectives, accepted_violation
                    ))

        if accepted:
            combined_population = np.vstack((population, np.asarray(accepted, dtype=np.int64)))
            combined_objectives = np.vstack((objectives, np.asarray(accepted_objectives, dtype=float)))
            combined_violations = np.concatenate((violation_values, np.asarray(accepted_violations)))
        else:
            combined_population, combined_objectives, combined_violations = (
                population, objectives, violation_values
            )
        if mopso_enabled:
            combined_particle_states = list(particle_states) + accepted_particle_states
        survivors, ranks, crowding = _select(
            selection_values(combined_objectives, combined_violations), combined_violations, cfg["mu"], cdp_enabled, combined_population
        )
        population = combined_population[survivors]
        objectives = combined_objectives[survivors]
        violation_values = combined_violations[survivors]
        if mopso_enabled:
            particle_states = [combined_particle_states[int(i)] for i in survivors]
            component.set_survivors(particle_states)
        generations_completed += 1

        if cdp_enabled:
            fronts, _ = constrained_non_dominated_sort(objectives, violation_values)
            first_front = fronts[0]
        else:
            fronts = fast_non_dominated_sort(selection_values(objectives, violation_values))
            first_front = fronts[0] if fronts else np.empty(0, dtype=np.int64)
        record = {
            "generation": generations_completed,
            "n_unique": int(evaluator.n_unique()), "n_calls": n_calls(evaluator),
            "n_proposals": n_proposals, **counters.as_dict(),
            "population": [int(i) for i in population_to_indices(population)],
            "population_F": objectives.tolist(),
            "population_violations": violation_values.tolist(),
            "front": [int(i) for i in first_front],
            "front_F": objectives[first_front].tolist(),
            "cdp_enabled": cdp_enabled, "safeguard_hit": stopped_by == "safeguard",
        }
        if callable(archive_counts):
            record["archive"] = archive_counts()
        record["component"] = component.name if component is not None else "none"
        record["component_proposals"] = moaco_proposals + mopso_proposals + randinject_proposals
        record["nsga2_proposals"] = other_proposals
        if moaco_enabled:
            record["moaco_proposals"] = moaco_proposals
            record["other_proposals"] = other_proposals
            record["moaco_offspring_target"] = moaco_cfg["n_ant"]
            record["pheromones"] = component.pheromones.tolist()
        if mopso_enabled:
            record["mopso_proposals"] = mopso_proposals
            record["mopso_particle_ids"] = [particle.particle_id for particle in particle_states]
        if randinject_enabled:
            record["randinject_proposals"] = randinject_proposals
        logger.log(record)
        if stop_generation:
            break
        if budget_used(evaluator, cfg["cache_enabled"]) >= cfg["max_unique"]:
            stopped_by = "max_unique"
        elif generations_completed >= cfg["max_generations"]:
            stopped_by = "max_generations"

    if stopped_by is None:
        stopped_by = "max_generations"
    final = {
        "achieved_unique": int(evaluator.n_unique()), "stopped_by": stopped_by,
        "total_proposals": n_proposals, "n_calls": n_calls(evaluator),
        **counters.as_dict(), "history": history.as_dict(),
        "generations_completed": generations_completed,
    }
    if method != "none" and "constraint_method" in config:
        final["constraint_history"] = constraint_history
    if callable(archive_counts):
        final["archive"] = archive_counts()
        evaluator.check_identities()
    if mopso_enabled:
        final["mopso_particles"] = [
            {
                "particle_id": particle.particle_id,
                "position": list(particle.position),
                "velocity": particle.velocity.tolist(),
                "personal_best_position": list(particle.personal_best_position),
                "personal_best_objectives": list(particle.personal_best_objectives),
                "personal_best_violation": particle.personal_best_violation,
            }
            for particle in particle_states
        ]
    logger.log(final)
    return final
