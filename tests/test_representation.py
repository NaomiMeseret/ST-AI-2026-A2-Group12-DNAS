import numpy as np
import pytest

from src.representation import is_valid, make_rngs, population_hash, to_index
from src.search import run_nsga2
from tests.helpers import ListLogger, make_config
from tests.fakes import FakeEvaluator


def run(seed=0, variant="main", **kw):
    ev, log = FakeEvaluator(), ListLogger()
    out = run_nsga2(make_config(seed, variant, **kw), ev, make_rngs(seed), log)
    return out, ev, log.records


def test_main_run_uses_exactly_1000_unique_and_stops_by_max_unique():
    out, ev, recs = run(0)
    assert out["achieved_unique"] == ev.n_unique() == 1000
    assert out["stopped_by"] == "max_unique" and not out["safeguard_hit"]
    assert out["generations_completed"] == 24
    assert recs[0]["type"] == "header" and recs[-1]["type"] == "final"
    gens = [r for r in recs if r["type"] == "generation"]
    assert [g["generation"] for g in gens] == list(range(25))
    assert all(g["n_unique"] <= 1000 for g in gens)
    assert gens[0]["n_unique"] == 40 and gens[0]["n_proposals"] == 40
    assert recs[-1]["achieved_unique"] == 1000


def test_population_stays_valid_unique_and_size_mu():
    out, _, _ = run(1)
    pop = out["population"]
    assert pop.shape == (40, 6) and out["objectives"].shape == (40, 2)
    assert all(is_valid(r) for r in pop)
    assert len({to_index(r) for r in pop}) == 40


def test_logs_consistent_with_evaluator():
    out, ev, recs = run(2)
    for g in (r for r in recs if r["type"] == "generation"):
        assert len(g["population"]) == 40 == len(g["population_n_trials"])
        assert all(0 <= f < 40 for f in g["front"])
        assert len(g["front_F"]) == len(g["front"])
    last = [r for r in recs if r["type"] == "generation"][-1]
    assert last["n_unique"] == ev.n_unique()


def test_same_seed_reproducible_and_different_seed_differs():
    a, _, ra = run(5)
    b, _, rb = run(5)
    c, _, _ = run(6)
    assert ra == rb
    assert not np.array_equal(a["population"], c["population"])


def test_mutation_off_shares_initial_population():
    _, _, rm = run(3, "main")
    _, _, ro = run(3, "mutation_off")
    assert rm[0]["initial_population"] == ro[0]["initial_population"]
    assert rm[0]["initial_population_hash"] == ro[0]["initial_population_hash"]
    assert rm[0]["config"]["mutation_enabled"] is True and ro[0]["config"]["mutation_enabled"] is False


def test_mutation_off_never_exceeds_budget_and_reports_stop_reason():
    out, ev, _ = run(4, "mutation_off")
    assert ev.n_unique() <= 1000 and out["achieved_unique"] == ev.n_unique()
    assert out["stopped_by"] in ("max_unique", "max_generations", "safeguard")
    assert out["n_duplicates"] >= 0


def test_safeguard_partial_generation_is_flagged_and_counted():
    out, ev, recs = run(0, max_proposals=100)
    assert out["stopped_by"] == "safeguard" and out["safeguard_hit"]
    assert out["total_proposals"] <= 100
    gens = [r for r in recs if r["type"] == "generation"]
    assert gens[-1]["safeguard_hit"] is True
    assert all(g["safeguard_hit"] is False for g in gens[:-1])
    assert ev.n_unique() == out["achieved_unique"] <= 1000
    assert gens[-1]["generation"] > out["generations_completed"]


def test_safeguard_at_zero_offspring_returns_parents():
    # proposals limit equals the initial 40: no offspring can be proposed
    out, ev, recs = run(0, max_proposals=40)
    gens = [r for r in recs if r["type"] == "generation"]
    assert out["stopped_by"] == "safeguard" and ev.n_unique() == 40
    assert gens[1]["population"] == gens[0]["population"]


def test_max_unique_and_generation_limits_tie_is_max_unique():
    out, _, _ = run(0, max_generations=3, max_unique=160)
    assert out["stopped_by"] == "max_unique" and out["achieved_unique"] == 160


def test_max_generations_reason_when_unique_budget_not_reached():
    out, _, _ = run(0, max_generations=2)
    assert out["stopped_by"] == "max_generations" and out["achieved_unique"] == 120


def test_elitism_front_never_gets_worse():
    _, _, recs = run(8)
    prev = None
    for g in (r for r in recs if r["type"] == "generation"):
        pts = np.array(g["front_F"])
        if prev is not None:
            for p in prev:   # every earlier front point is dominated-or-equalled by some current point
                assert np.any(np.all(pts <= p, axis=1))
        prev = pts


def test_search_improves_on_initial_front():
    out, _, recs = run(9)
    gens = [r for r in recs if r["type"] == "generation"]
    first, last = np.array(gens[0]["front_F"]), np.array(gens[-1]["front_F"])
    assert last[:, 0].min() <= first[:, 0].min() and last[:, 1].min() <= first[:, 1].min()


def test_used_evaluator_rejected_and_bad_config():
    ev = FakeEvaluator()
    ev.evaluate((0, 1, 2, 3, 4, 0))
    with pytest.raises(ValueError):
        run_nsga2(make_config(0), ev, make_rngs(0), ListLogger())
    with pytest.raises(ValueError):
        make_config(0, "nope")
    cfg = make_config(0)
    cfg["mutation_enabled"] = False
    with pytest.raises(ValueError):
        run_nsga2(cfg, FakeEvaluator(), make_rngs(0), ListLogger())
