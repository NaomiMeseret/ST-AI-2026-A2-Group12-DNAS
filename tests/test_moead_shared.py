"""MOEA/D through the shared proposal function: one evaluation per architecture."""
from src.baselines import run_moead
from src.baselines.moead_shared import closing_record, shared_process_fn
from src.proposal import ProposalCounters
from src.representation import make_rngs
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def go(seed=0, **kw):
    ev, lg, counters, rngs = CountingEvaluator(), ListLogger(), ProposalCounters(), make_rngs(seed)
    fn = shared_process_fn(repair_enabled=True, cache_enabled=True,
                           repair_rng=rngs.repair, counters=counters)
    out = run_moead({"seed": seed, **kw}, ev, rngs, lg, process_fn=fn)
    return out, ev, counters, closing_record(out, counters, ev)


def test_budget_reached_and_no_double_evaluation():
    out, ev, counters, last = go()
    assert out["achieved_unique"] == ev.n_unique() == 1000
    assert len(ev.evaluated) == 1000           # every architecture evaluated exactly once
    assert len(last["history"]["index"]) == 1000
    assert last["total_proposals"] <= 10000


def test_closing_record_has_the_shared_counters():
    _, _, _, last = go(seed=1, max_unique=200)
    for key in ("n_calls", "n_invalid", "n_infeasible", "n_repaired", "n_repair_failed", "n_duplicates"):
        assert key in last


def test_same_seed_same_history():
    a = go(seed=4, max_unique=200)[3]["history"]
    b = go(seed=4, max_unique=200)[3]["history"]
    c = go(seed=5, max_unique=200)[3]["history"]
    assert a == b and a != c
