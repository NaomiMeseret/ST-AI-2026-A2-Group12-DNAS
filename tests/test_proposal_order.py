"""T3: the shared processing function, connectivity repair and the repair stream."""
import itertools

import numpy as np
import pytest

from src.proposal import ProposalCounters, Status, process_proposal
from src.representation import (
    from_index, is_connected, is_feasible, make_rngs, repair_connectivity,
)
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger

ALL = [tuple(int(c) for c in x) for x in itertools.product(range(5), repeat=6)]
DISCONNECTED = [x for x in ALL if not is_connected(x)]
INFEASIBLE_EXAMPLE = (1, 0, 0, 0, 0, 0)          # only edge 0->1: no path to node 3


def run(x, ev=None, **kw):
    ev = ev or CountingEvaluator()
    c = ProposalCounters()
    kw.setdefault("repair_enabled", False)
    if kw["repair_enabled"]:
        kw.setdefault("repair_rng", np.random.default_rng(0))
    return process_proposal(x, ev, c, **kw), c, ev


def test_exactly_341_encodings_are_disconnected():
    assert len(DISCONNECTED) == 341
    assert len(ALL) == 15625


def test_invalid_is_rejected_before_repair_and_never_evaluated():
    calls = []
    for bad in [(1, 2, 3, 4, 5, 0), (1, 2, 3), (1.5, 0, 0, 0, 0, 0), "abc", None]:
        res, c, ev = run(bad, repair_enabled=True, repair_fn=lambda a, r: calls.append(a) or a)
        assert res.status is Status.INVALID and c.n_invalid == 1
        assert ev.evaluated == []
    assert calls == []                                    # repair never reached


def test_every_disconnected_encoding_is_repaired_by_one_changed_edge():
    rng = np.random.default_rng(1)
    for x in DISCONNECTED:
        res, c, ev = run(x, repair_enabled=True, repair_rng=rng)
        assert res.status is Status.EVALUATED
        assert is_feasible(res.arch)
        assert sum(a != b for a, b in zip(x, res.arch)) == 1
        assert x[[i for i in range(6) if x[i] != res.arch[i]][0]] == 0   # a zero edge changed
        assert (c.n_infeasible, c.n_repaired, c.n_repair_failed) == (1, 1, 0)


def test_feasible_proposal_is_untouched_and_draws_no_random_number():
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    res, c, _ = run((1, 2, 3, 4, 0, 1), repair_enabled=True, repair_rng=rng)
    assert res.arch == (1, 2, 3, 4, 0, 1) and c.n_repaired == 0
    assert rng.bit_generator.state == before


def test_failed_repair_is_rejected_counted_and_never_evaluated():
    res, c, ev = run(INFEASIBLE_EXAMPLE, repair_enabled=True, repair_fn=lambda a, r: a)  # does nothing
    assert res.status is Status.REPAIR_FAILED
    assert (c.n_infeasible, c.n_repaired, c.n_repair_failed) == (1, 0, 1)
    assert ev.evaluated == [] and ev.n_calls() == 0
    res, c, ev = run(INFEASIBLE_EXAMPLE, repair_enabled=True, repair_fn=lambda a, r: None)
    assert res.status is Status.REPAIR_FAILED and ev.evaluated == []


def test_changed_but_still_disconnected_repair_counts_as_failed_only():
    result, counters, evaluator = run(
        INFEASIBLE_EXAMPLE,
        repair_enabled=True,
        repair_fn=lambda arch, _rng: (0, 0, 1, 0, 0, 0),
    )
    assert result.status is Status.REPAIR_FAILED
    assert counters.n_infeasible == 1
    assert counters.n_repaired == 0 and counters.n_repair_failed == 1
    assert evaluator.evaluated == []
    res, c, ev = run(INFEASIBLE_EXAMPLE, repair_enabled=True, repair_fn=lambda a, r: (9, 9, 9, 9, 9, 9))
    assert res.status is Status.REPAIR_FAILED and ev.evaluated == []


def test_repair_off_rejects_infeasible_cell_without_repairing_or_evaluating():
    res, c, ev = run(INFEASIBLE_EXAMPLE, repair_enabled=False)
    assert res.status is Status.INFEASIBLE and res.arch is None
    assert (c.n_infeasible, c.n_repaired, c.n_repair_failed) == (1, 0, 0)
    assert ev.evaluated == [] and ev.n_calls() == 0


def test_order_is_validity_repair_feasibility_cache_evaluate():
    log = []

    class Spy(CountingEvaluator):
        def is_cached(self, a):
            log.append("cache")
            return super().is_cached(a)

        def evaluate(self, a):
            log.append("evaluate")
            return super().evaluate(a)

    def spy_repair(a, rng):
        log.append("repair")
        return repair_connectivity(a, rng)

    run(INFEASIBLE_EXAMPLE, Spy(), repair_enabled=True, repair_fn=spy_repair)
    assert log == ["repair", "cache", "evaluate"]


def test_repaired_duplicate_counts_as_repaired_and_as_duplicate():
    ev = CountingEvaluator()
    rng = np.random.default_rng(5)
    first, _, _ = run(INFEASIBLE_EXAMPLE, ev, repair_enabled=True, repair_rng=rng)
    c = ProposalCounters()
    # repair the same cell with a rng that picks the same result
    again = process_proposal(INFEASIBLE_EXAMPLE, ev, c, repair_enabled=True,
                             repair_rng=np.random.default_rng(5))
    assert again.status is Status.DUPLICATE and again.arch == first.arch
    assert (c.n_repaired, c.n_duplicates) == (1, 1)


def test_cache_on_rejects_duplicates_and_cache_off_evaluates_them_again():
    ev = CountingEvaluator(cache_enabled=True)
    run((1, 1, 1, 1, 1, 1), ev)
    res, c, _ = run((1, 1, 1, 1, 1, 1), ev)
    assert res.status is Status.DUPLICATE and c.n_duplicates == 1 and ev.n_calls() == 1
    ev = CountingEvaluator(cache_enabled=False)
    run((1, 1, 1, 1, 1, 1), ev, cache_enabled=False)
    res, c, _ = run((1, 1, 1, 1, 1, 1), ev, cache_enabled=False)
    assert res.status is Status.EVALUATED and c.n_duplicates == 0
    assert ev.n_calls() == 2 and ev.n_unique() == 1


def test_repair_on_requires_the_repair_stream():
    with pytest.raises(ValueError):
        run((1, 1, 1, 1, 1, 1), repair_enabled=True, repair_rng=None)


def test_repair_stream_does_not_shift_the_other_streams():
    a, b = make_rngs(11), make_rngs(11)
    b.repair.random(1000)                                  # use the repair stream heavily
    for name in ("init", "variation", "selection"):
        assert getattr(a, name).random(20).tolist() == getattr(b, name).random(20).tolist()


def _history(seed, **cfg):
    base = dict(seed=seed, variant="main", mu=40, lam=40, max_generations=24,
                max_unique=1000, max_proposals=10000, pc=0.9, pm=1 / 6, mutation_enabled=True)
    base.update(cfg)
    lg = ListLogger()
    out = run_nsga2(base, CountingEvaluator(), make_rngs(seed), lg)
    return out, lg.records


def test_repair_on_and_off_evaluate_only_feasible_offspring():
    on_infeasible = off_infeasible = 0
    for seed in range(3):
        on, _ = _history(seed, repair_enabled=True)
        off, _ = _history(seed, variant="no_repair", repair_enabled=False)
        on_infeasible += sum(not is_connected(from_index(i)) for i in on["history"]["index"][40:])
        off_infeasible += sum(not is_connected(from_index(i)) for i in off["history"]["index"][40:])
        assert on["n_repair_failed"] == 0 and off["n_repaired"] == 0
        assert on["n_repaired"] > 0
    assert on_infeasible == 0
    assert off_infeasible == 0


def test_repair_on_and_off_start_from_the_same_unrepaired_population():
    _, on = _history(4, repair_enabled=True)
    _, off = _history(4, variant="no_repair", repair_enabled=False)
    assert on[0]["initial_population_hash"] == off[0]["initial_population_hash"]
    assert on[0]["initial_population"] == off[0]["initial_population"]
