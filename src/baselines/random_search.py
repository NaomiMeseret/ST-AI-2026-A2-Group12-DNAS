"""Random Search baseline.

Random Search has no initial population. Each uniform sample from the
variation stream goes through the shared proposal processor before evaluation.
"""
from __future__ import annotations

import numpy as np

from src.proposal import ProposalCounters, Status, budget_used, n_calls, process_proposal
from src.representation import SPACE_SIZE, from_index
from src.runlog import EvaluationHistory

from .common import (archive_log_fields, check_interfaces, class_budget_adapter, header_record,
                     phase3_class_budget, validated_baseline_config)


def run_random_search(config, evaluator, rngs, logger, *, spec=None, space=None) -> dict:
    cfg = validated_baseline_config(config, "random_search")
    if space is not None and spec is not None:
        raise ValueError("space and spec are mutually exclusive")
    if phase3_class_budget(cfg):
        evaluator = class_budget_adapter(evaluator, cfg, spec=spec, space=space)
    check_interfaces(cfg, evaluator, rngs, logger)
    cache_enabled = cfg["cache_enabled"]
    counters = ProposalCounters()
    history = space.history() if space is not None else EvaluationHistory(spec)

    logger.log(header_record(cfg, [], spec, space=space) if space is not None else
               header_record(cfg, np.empty((0, 6), dtype=np.int64), spec))

    n_proposals = 0
    stopped_by = None
    while stopped_by is None:
        if budget_used(evaluator, cache_enabled) >= cfg["max_unique"]:
            stopped_by = "max_unique" if cache_enabled else "max_calls"
            break
        if n_proposals >= cfg["max_proposals"]:
            stopped_by = "safeguard"
            break
        proposal = (space.initialize(rngs.variation, 1)[0] if space is not None else
                    from_index(int(rngs.variation.integers(SPACE_SIZE))) if spec is None
                    else spec.random_architecture(rngs.variation))
        n_proposals += 1
        out = process_proposal(
            proposal, evaluator, counters,
            repair_enabled=cfg["repair_enabled"], cache_enabled=cache_enabled,
            repair_rng=rngs.repair,
            spec=spec, space=space,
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
