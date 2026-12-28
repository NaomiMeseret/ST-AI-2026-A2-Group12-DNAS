"""Adapter that runs MOEA/D through the shared proposal function (owner: Mahi).

MOEA/D (src/baselines/moead.py) evaluates an accepted architecture itself, but
the shared `process_proposal` evaluates inside the call. The shim below shows the
real cache to the shared function and swallows its evaluation, so validity,
repair, feasibility and the cache follow the protocol, and the real evaluation
still happens exactly once, in MOEA/D's own loop.
"""
from __future__ import annotations

from src.proposal import ProposalCounters, Status, n_calls, process_proposal
from src.representation import to_index
from src.runlog import EvaluationHistory


class _DryEvaluator:
    def __init__(self, real):
        self._real = real

    def is_cached(self, x):
        return self._real.is_cached(x)

    def is_archived(self, x):
        return self._real.is_archived(x)

    def evaluate(self, x):          # never reaches the benchmark
        return (0.0, 0.0)


def shared_process_fn(*, repair_enabled, cache_enabled, repair_rng, counters: ProposalCounters,
                      reuse_cached=False, space=None):
    def process(child, evaluator):
        out = process_proposal(
            child, _DryEvaluator(evaluator), counters,
            repair_enabled=repair_enabled, cache_enabled=cache_enabled, repair_rng=repair_rng,
            reuse_cached=reuse_cached, space=space,
        )
        if out.status is Status.EVALUATED:
            return "accepted", out.arch
        return out.status.value, None   # "invalid", "duplicate" or "repair_failed"
    process.counters = counters
    process.reuse_cached = reuse_cached
    return process


def closing_record(result: dict, counters: ProposalCounters, evaluator) -> dict:
    """Last log record, shaped like the other methods' final record."""
    history = EvaluationHistory()
    for arch, f1, f2 in result["history"]:
        history.add(arch, (f1, f2))
    return {
        "method": "moead",
        "achieved_unique": int(evaluator.n_unique()),
        "stopped_by": result["stopped_by"],
        "total_proposals": result["total_proposals"],
        "n_calls": n_calls(evaluator),
        **counters.as_dict(),
        "history": history.as_dict(),
    }
