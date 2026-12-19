"""T7: Random Search and REA."""
import numpy as np
import pytest

from src.baselines import run_random_search, run_regularized_evolution
from src.baselines.regularized_evolution import tournament_winner
from src.representation import from_index, is_connected, make_rngs
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger

RUNNERS = [run_random_search, run_regularized_evolution]


def go(runner, seed=0, cache_enabled=True, **kw):
    ev, lg = CountingEvaluator(cache_enabled=cache_enabled), ListLogger()
    cfg = {"seed": seed, "cache_enabled": cache_enabled, **kw}
    out = runner(cfg, ev, make_rngs(seed), lg)
    return out, ev, lg.records


@pytest.mark.parametrize("runner", RUNNERS)
def test_budget_is_respected_and_logged(runner):
    out, ev, records = go(runner)
    assert out["achieved_unique"] == ev.n_unique() == 1000
    assert out["stopped_by"] == "max_unique"
    assert len(out["history"]["index"]) == 1000 == len(out["history"]["f1"]) == len(out["history"]["f2"])
    assert records[-1] is out or records[-1] == out
    assert out["total_proposals"] <= 10000


@pytest.mark.parametrize("runner", RUNNERS)
def test_same_seed_gives_the_same_run_and_different_seed_does_not(runner):
    a, _, _ = go(runner, seed=5, max_unique=300)
    b, _, _ = go(runner, seed=5, max_unique=300)
    c, _, _ = go(runner, seed=6, max_unique=300)
    assert a["history"] == b["history"] and a["total_proposals"] == b["total_proposals"]
    assert a["history"] != c["history"]


@pytest.mark.parametrize("runner", RUNNERS)
def test_shared_initial_population_with_nsga2(runner):
    _, _, rec = go(runner, seed=7, max_unique=100)
    lg = ListLogger()
    run_nsga2({"seed": 7, "variant": "main", "mu": 40, "lam": 40, "max_generations": 1,
               "max_unique": 100, "max_proposals": 10000, "pc": 0.9, "pm": 1 / 6,
               "mutation_enabled": True}, CountingEvaluator(), make_rngs(7), lg)
    assert rec[0]["initial_population_hash"] == lg.records[0]["initial_population_hash"]
    assert rec[0]["initial_population"] == lg.records[0]["initial_population"]


@pytest.mark.parametrize("runner", RUNNERS)
def test_repair_on_evaluates_only_feasible_proposals_after_the_start(runner):
    out, _, _ = go(runner, seed=1, repair_enabled=True)
    assert all(is_connected(from_index(i)) for i in out["history"]["index"][40:])
    assert out["n_repair_failed"] == 0


@pytest.mark.parametrize("runner", RUNNERS)
def test_repair_off_evaluates_disconnected_cells_too(runner):
    bad = 0
    for seed in range(3):
        out, _, _ = go(runner, seed=seed, repair_enabled=False)
        bad += sum(not is_connected(from_index(i)) for i in out["history"]["index"][40:])
        assert out["n_repaired"] == 0
    assert bad > 0


@pytest.mark.parametrize("runner", RUNNERS)
def test_cache_off_budget_is_benchmark_calls(runner):
    out, ev, _ = go(runner, cache_enabled=False, max_unique=300)
    assert ev.n_calls() == out["n_calls"] == 300
    assert out["stopped_by"] == "max_calls" and out["n_duplicates"] == 0


@pytest.mark.parametrize("runner", RUNNERS)
def test_safeguard_stops_a_run_that_cannot_reach_the_budget(runner):
    out, ev, _ = go(runner, max_unique=50, max_proposals=60)
    assert out["total_proposals"] <= 60
    assert out["stopped_by"] in ("max_unique", "safeguard")


@pytest.mark.parametrize("runner", RUNNERS)
def test_rejects_a_used_evaluator_and_bad_config(runner):
    ev = CountingEvaluator()
    ev.evaluate((1, 1, 1, 1, 1, 1))
    with pytest.raises(ValueError):
        runner({"seed": 0}, ev, make_rngs(0), ListLogger())
    with pytest.raises(ValueError):
        runner({"seed": -1}, CountingEvaluator(), make_rngs(0), ListLogger())
    with pytest.raises(ValueError):
        runner({"seed": 0, "max_unique": 10}, CountingEvaluator(), make_rngs(0), ListLogger())


def test_rea_population_stays_40_and_the_oldest_member_leaves(monkeypatch):
    # record the population REA samples from at every step
    sizes, first = [], []
    import src.baselines.regularized_evolution as rea
    real = rea.tournament_winner

    def spy(members, sample, lo, hi):
        sizes.append(len(members))
        first.append(members[0][0])
        return real(members, sample, lo, hi)

    monkeypatch.setattr(rea, "tournament_winner", spy)
    out, _, _ = go(run_regularized_evolution, seed=2, max_unique=200)
    assert set(sizes) == {40}
    hist = [from_index(i) for i in out["history"]["index"]]
    # after k children joined, the oldest member is the (k)-th evaluated architecture
    assert first[0] == hist[0]
    assert first[-1] == hist[len(hist) - 41]


def test_rea_tournament_picks_the_lowest_weighted_fitness():
    members = [("a", 0.5, 100.0), ("b", 0.1, 100.0), ("c", 0.9, 0.0), ("d", 0.2, 50.0)]
    lo, hi = (0.1, 0.0), (0.9, 100.0)
    # fitness: a 0.5*0.5+0.5*1=0.75, b 0+0.5=0.5, c 0.5+0=0.5, d 0.125+0.25=0.375
    assert tournament_winner(members, [0, 1, 2, 3], lo, hi) == 3
    assert tournament_winner(members, [0, 1, 2], lo, hi) == 1          # tie b/c: first sampled wins
    assert tournament_winner(members, [2, 1], lo, hi) == 2
    assert tournament_winner(members, [0], lo, hi) == 0
    assert tournament_winner(members, [0, 1], (1, 1), (1, 1)) == 0       # flat range: all fitness 0


def test_rea_uses_mutation_only_and_never_crossover(monkeypatch):
    import src.search as search_mod
    calls = []
    monkeypatch.setattr(search_mod, "crossover", lambda *a, **k: calls.append(1))
    go(run_regularized_evolution, seed=0, max_unique=120)
    assert calls == []


def test_random_search_never_reads_the_selection_stream():
    rngs = make_rngs(3)
    ref = make_rngs(3).selection.bit_generator.state
    run_random_search({"seed": 3, "max_unique": 100}, CountingEvaluator(), rngs, ListLogger())
    assert rngs.selection.bit_generator.state == ref


def test_baselines_do_not_read_test_accuracy_or_the_exact_front():
    import pathlib
    for f in pathlib.Path("src/baselines").glob("*.py"):
        text = f.read_text()
        assert "test_accuracy" not in text and "exact_front" not in text
