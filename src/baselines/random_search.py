"""Random Search baseline.

Random Search has no initial population. Each uniform sample from the
variation stream goes through the shared proposal processor before evaluation.
"""
from __future__ import annotations

import numpy as np

from src.proposal import ProposalCounters, Status, budget_used, n_calls, process_proposal
from src.representation import SPACE_SIZE, from_index
from src.runlog import EvaluationHistory

from .common import archive_log_fields, check_interfaces, header_record, validated_baseline_config


def run_random_search(config, evaluator, rngs, logger, *, spec=None) -> dict:
    cfg = validated_baseline_config(config, "random_search")
    check_interfaces(cfg, evaluator, rngs, logger)
    cache_enabled = cfg["cache_enabled"]
    counters, history = ProposalCounters(), EvaluationHistory(spec)

    logger.log(header_record(cfg, np.empty((0, 6), dtype=np.int64), spec))

    n_proposals = 0
    stopped_by = None
    while stopped_by is None:
        if budget_used(evaluator, cache_enabled) >= cfg["max_unique"]:
            stopped_by = "max_unique" if cache_enabled else "max_calls"
            break
        if n_proposals >= cfg["max_proposals"]:
            stopped_by = "safeguard"
            break
        proposal = (from_index(int(rngs.variation.integers(SPACE_SIZE))) if spec is None
                    else spec.random_architecture(rngs.variation))
        n_proposals += 1
        out = process_proposal(
            proposal, evaluator, counters,
            repair_enabled=cfg["repair_enabled"], cache_enabled=cache_enabled,
            repair_rng=rngs.repair,
            spec=spec,
        )
        if out.status is Status.EVALUATED:
            history.add(out.arch, out.objectives)

    result = {
        "achieved_unique": int(evaluator.n_unique()),
        "stopped_by": stopped_by,
        "total_proposals": n_proposals,
        "n_calls": n_calls(evaluator),
        "safeguard_hit": stopped_by == "safeguard",
        **counters.as_dict(),
        "history": history.as_dict(),
    }
    result.update(archive_log_fields(evaluator))
    logger.log(result)
    return result
