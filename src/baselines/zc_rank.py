"""ZC-Rank baseline (owner: Mahi).

Scores `n_scored` distinct architectures with one zero-cost proxy (NASWOT,
or SynFlow if NASWOT is unavailable), then proposes them best score first
through the shared processing function. Proxy cost is outside the query
budget. Scored and queried counts are logged separately.
`scores` is an array of length SPACE_SIZE indexed like from_index().
Higher score = better.
"""
from __future__ import annotations

import hashlib

import numpy as np

from src.proposal import ProposalCounters, Status, budget_used, n_calls, process_proposal
from src.representation import SPACE_SIZE, from_index
from src.runlog import EvaluationHistory, revision

from .common import archive_log_fields, check_interfaces, validated_baseline_config


def run_zc_rank(config, evaluator, rngs, logger, scores, *, spec=None) -> dict:
    if spec is not None and spec.name != "nasbench201":
        raise ValueError("ZC-Rank is supported only where a matching official NB201 score table exists")
    cfg = validated_baseline_config(config, "zc_rank", extra={"n_scored": 5000})
    check_interfaces(cfg, evaluator, rngs, logger)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (SPACE_SIZE,) or not np.isfinite(scores).all():
        raise ValueError(f"scores must be {SPACE_SIZE} finite numbers")
    n_scored = cfg["n_scored"]
    if n_scored > SPACE_SIZE:
        raise ValueError("n_scored cannot exceed the search space size")
    cache_enabled = cfg["cache_enabled"]
    counters, history = ProposalCounters(), EvaluationHistory()

    sampled = rngs.variation.choice(SPACE_SIZE, size=n_scored, replace=False)
    ranked = sampled[np.lexsort((sampled, -scores[sampled]))]  # best score first
    rev = revision()
    logger.log({
        "seed": int(cfg["seed"]), "variant": cfg["variant"], "config": dict(cfg),
        "commit": rev, "tested_commit": rev,
        "n_scored": int(n_scored),
        "scored_hash": hashlib.sha256(np.sort(sampled).tobytes()).hexdigest(),
    })

    n_queried = 0
    stopped_by = "candidates_exhausted"
    for idx in ranked:
        if budget_used(evaluator, cache_enabled) >= cfg["max_unique"]:
            stopped_by = "max_unique" if cache_enabled else "max_calls"
            break
        if n_queried >= cfg["max_proposals"]:
            stopped_by = "safeguard"
            break
        n_queried += 1
        out = process_proposal(
            from_index(int(idx)), evaluator, counters,
            repair_enabled=cfg["repair_enabled"], cache_enabled=cache_enabled,
            repair_rng=rngs.repair,
        )
        if out.status is Status.EVALUATED:
            history.add(out.arch, out.objectives)

    result = {
        "achieved_unique": int(evaluator.n_unique()),
        "stopped_by": stopped_by,
        "n_scored": int(n_scored),
        "n_queried": n_queried,
        "total_proposals": n_queried,
        "n_calls": n_calls(evaluator),
        **counters.as_dict(),
        "history": history.as_dict(),
    }
    result.update(archive_log_fields(evaluator))
    logger.log(result)
    return result
