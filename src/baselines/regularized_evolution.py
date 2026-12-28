"""Regularized (aging) Evolution baseline, REA (owner: Rahel).

Population 40 (the shared initial population of the seed), tournament of 10
sampled without replacement, MUTATION ONLY with our mutation operator. The
oldest member is removed whenever a child joins.

REA is single-objective, so it needs one fitness (lower is better):

    fitness = 0.5 * scaled error + 0.5 * scaled FLOPs

Each objective is min-max scaled with the minimum and maximum seen SO FAR in
this run (online scaling; the search never reads benchmark-wide ranges or the
exact front). The 0.5/0.5 weighting is a choice of this study and is disclosed
in the paper. Children go through the shared processing function like every
other method.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from src.operators import mutate
from src.proposal import ProposalCounters, Status, budget_used, n_calls, process_proposal
from src.representation import initial_population
from src.runlog import EvaluationHistory

from .common import (
    archive_log_fields, check_interfaces, class_budget_adapter, evaluated_architecture,
    header_record, phase3_class_budget, validated_baseline_config,
)

W_ERROR = 0.5
W_FLOPS = 0.5


def _scaled(value: float, lo: float, hi: float) -> float:
    """Scale a minimized objective to [0, 1]; a constant range maps to 0."""
    return 0.0 if hi <= lo else (value - lo) / (hi - lo)


def tournament_winner(members, sample_positions, lo, hi) -> int:
    """Position (in `members`) of the sampled member with the lowest fitness.

    `members` is a sequence of (arch, f1, f2); `lo`/`hi` are the running
    (min, max) of (f1, f2). Ties go to the member sampled first.
    """
    best, best_fit = None, None
    for pos in sample_positions:
        _, f1, f2 = members[pos]
        fit = W_ERROR * _scaled(f1, lo[0], hi[0]) + W_FLOPS * _scaled(f2, lo[1], hi[1])
        if best_fit is None or fit < best_fit:
            best, best_fit = int(pos), fit
    return best


def run_regularized_evolution(config, evaluator, rngs, logger, *, spec=None, space=None) -> dict:
    cfg = validated_baseline_config(config, "rea", extra={"tournament": 10})
    if space is not None and spec is not None:
        raise ValueError("space and spec are mutually exclusive")
    class_budget = phase3_class_budget(cfg)
    if class_budget:
        evaluator = class_budget_adapter(evaluator, cfg, spec=spec, space=space)
    check_interfaces(cfg, evaluator, rngs, logger)
    cache_enabled = cfg["cache_enabled"]
    counters = ProposalCounters()
    history = space.history() if space is not None else EvaluationHistory(spec)

    init = (space.initialize(rngs.init, cfg["mu"]) if space is not None else
            initial_population(rngs.init, cfg["mu"]) if spec is None else spec.initial_population(rngs.init, cfg["mu"]))
    members: deque = deque()
    lo = [np.inf, np.inf]
    hi = [-np.inf, -np.inf]

    def note(arch, f1, f2, *, record=True):
        if record:
            history.add(evaluated_architecture(evaluator, arch) if class_budget else arch, (f1, f2))
        lo[0], lo[1] = min(lo[0], f1), min(lo[1], f2)
        hi[0], hi[1] = max(hi[0], f1), max(hi[1], f2)

    for row in init:
        arch = row if space is not None else tuple(int(v) for v in row) if spec is None else spec.as_arch(row)
        calls_before = n_calls(evaluator)
        f1, f2 = (float(v) for v in evaluator.evaluate(arch))
        note(arch, f1, f2, record=n_calls(evaluator) > calls_before)
        members.append((arch, f1, f2))
    logger.log(header_record(cfg, init, spec, space=space))

    n_proposals = cfg["mu"]
    stopped_by = None
    while stopped_by is None:
        if budget_used(evaluator, cache_enabled) >= cfg["max_unique"]:
            stopped_by = "max_unique" if cache_enabled else "max_calls"
            break
        if n_proposals >= cfg["max_proposals"]:
            stopped_by = "safeguard"
            break
        size = min(cfg["tournament"], len(members))
        sample = rngs.selection.choice(len(members), size=size, replace=False)
        parent = members[tournament_winner(members, sample, lo, hi)][0]
        child = (space.mutate(parent, rngs.variation, cfg["pm"], cfg["mutation_enabled"]) if space is not None else
                 mutate(parent, rngs.variation, pm=cfg["pm"], enabled=cfg["mutation_enabled"])
                 if spec is None else spec.mutate(parent, rngs.variation, cfg["pm"], cfg["mutation_enabled"]))
        n_proposals += 1
        calls_before = n_calls(evaluator)
        out = process_proposal(
            child, evaluator, counters,
            repair_enabled=cfg["repair_enabled"], cache_enabled=cache_enabled,
            repair_rng=rngs.repair,
            spec=spec, space=space,
            reuse_cached=class_budget,
        )
        # Graph-space repeats reuse the archived objective record but do not
        # displace a distinct population member. This keeps aging tied to new
        # offspring classes and avoids a population of identical graphs.
        if out.status is Status.EVALUATED and not (space is not None and out.reused):
            f1, f2 = out.objectives
            note(out.arch, f1, f2, record=n_calls(evaluator) > calls_before)
            members.append((out.arch, f1, f2))
            members.popleft()                      # aging: the oldest member leaves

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
