"""Random Search baseline (owner: Rahel).

The first `mu` evaluations are the shared initial population of the seed (the
same 40 architectures NSGA-II starts from). After that each proposal is a
uniformly random encoding drawn from the variation stream and sent through the
shared processing function, exactly like an NSGA-II offspring: valid ->
repair if infeasible (when on) -> feasible -> cache -> evaluate.
Stops at the budget or at the 10,000-proposal safeguard.
"""
from __future__ import annotations

import numpy as np

from src.proposal import ProposalCounters, Status, budget_used, n_calls, process_proposal
from src.representation import SPACE_SIZE, from_index, initial_population
from src.runlog import EvaluationHistory

from .common import check_interfaces, header_record, validated_baseline_config


def run_random_search(config, evaluator, rngs, logger) -> dict:
    cfg = validated_baseline_config(config, "random_search")
    check_interfaces(cfg, evaluator, rngs, logger)
    cache_enabled = cfg["cache_enabled"]
    counters, history = ProposalCounters(), EvaluationHistory()

    population = initial_population(rngs.init, cfg["mu"])
    for row in population:
        arch = tuple(int(v) for v in row)
        history.add(arch, evaluator.evaluate(arch))
    logger.log(header_record(cfg, population))

    n_proposals = cfg["mu"]
    stopped_by = None
    while stopped_by is None:
        if budget_used(evaluator, cache_enabled) >= cfg["max_unique"]:
            stopped_by = "max_unique" if cache_enabled else "max_calls"
            break
        if n_proposals >= cfg["max_proposals"]:
            stopped_by = "safeguard"
            break
        proposal = from_index(int(rngs.variation.integers(SPACE_SIZE)))
        n_proposals += 1
        out = process_proposal(
            proposal, evaluator, counters,
            repair_enabled=cfg["repair_enabled"], cache_enabled=cache_enabled,
            repair_rng=rngs.repair,
        )
        if out.status is Status.EVALUATED:
            history.add(out.arch, out.objectives)

    result = {
        "achieved_unique": int(evaluator.n_unique()),
        "stopped_by": stopped_by,
        "total_proposals": n_proposals,
        "n_calls": n_calls(evaluator),
        **counters.as_dict(),
        "history": history.as_dict(),
    }
    logger.log(result)
    return result
