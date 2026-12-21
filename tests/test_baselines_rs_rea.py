"""T7: Random Search and REA."""
import numpy as np
import pytest

from src.baselines import run_random_search, run_regularized_evolution
from src.baselines.regularized_evolution import W_ERROR, W_FLOPS, _scaled, tournament_winner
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


def test_rea_shares_initial_population_with_nsga2():
    _, _, rec = go(run_regularized_evolution, seed=7, max_unique=100)
    lg = ListLogger()
    run_nsga2({"seed": 7, "variant": "main", "mu": 40, "lam": 40, "max_generations": 1,
               "max_unique": 100, "max_proposals": 10000, "pc": 0.9, "pm": 1 / 6,
               "mutation_enabled": True}, CountingEvaluator(), make_rngs(7), lg)
    assert rec[0]["initial_population_hash"] == lg.records[0]["initial_population_hash"]
    assert rec[0]["initial_population"] == lg.records[0]["initial_population"]


@pytest.mark.parametrize("runner", RUNNERS)
def test_repair_on_evaluates_only_feasible_proposals(runner):
    out, _, _ = go(runner, seed=1, repair_enabled=True)
    start = 40 if runner is run_regularized_evolution else 0
    assert all(is_connected(from_index(i)) for i in out["history"]["index"][start:])
    assert out["n_repair_failed"] == 0


@pytest.mark.parametrize("runner", RUNNERS)
def test_repair_off_rejects_disconnected_proposals(runner):
    for seed in range(3):
        out, _, _ = go(runner, seed=seed, repair_enabled=False)
        assert out["n_repaired"] == 0
        assert out["n_infeasible"] > 0
        start = 40 if runner is run_regularized_evolution else 0
        assert all(is_connected(from_index(i)) for i in out["history"]["index"][start:])


def test_random_search_has_no_initial_population():
    out, _, records = go(run_random_search, seed=7, max_unique=100)
    assert records[0]["initial_population"] == []
    assert out["total_proposals"] == 100
    assert out["n_infeasible"] > 0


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


def test_rea_online_minmax_scaling_maps_bounds_and_intermediate_values():
    assert _scaled(10.0, 10.0, 30.0) == 0.0
    assert _scaled(20.0, 10.0, 30.0) == 0.5
    assert _scaled(30.0, 10.0, 30.0) == 1.0


def test_rea_constant_objective_range_is_zero_without_division():
    assert _scaled(7.0, 7.0, 7.0) == 0.0


def test_rea_uses_equal_weights_and_minimizes_weighted_scaled_fitness():
    assert W_ERROR == W_FLOPS == 0.5
    # A: 0.5*0.4 + 0.5*1.0 = 0.7; B: 0.5*0.8 + 0.5*0.4 = 0.6.
    members = [("A", 0.4, 10.0), ("B", 0.8, 4.0)]
    assert tournament_winner(members, [0, 1], (0.0, 0.0), (1.0, 10.0)) == 1


def test_rea_online_bounds_include_initial_members_and_accepted_children(monkeypatch):
    import src.baselines.regularized_evolution as rea

    evaluator = CountingEvaluator()
    ranges = []
    real = rea.tournament_winner

    def spy(members, sample_positions, lo, hi):
        ranges.append((evaluator.n_unique(), tuple(lo), tuple(hi)))
        return real(members, sample_positions, lo, hi)

    monkeypatch.setattr(rea, "tournament_winner", spy)
    out = run_regularized_evolution(
        {"seed": 17, "max_unique": 42}, evaluator, make_rngs(17), ListLogger()
    )
    f = np.column_stack((out["history"]["f1"], out["history"]["f2"]))

    at_40 = next((lo, hi) for n, lo, hi in ranges if n == 40)
    at_41 = next((lo, hi) for n, lo, hi in ranges if n == 41)
    assert at_40 == (tuple(f[:40].min(axis=0)), tuple(f[:40].max(axis=0)))
    assert at_41 == (tuple(f[:41].min(axis=0)), tuple(f[:41].max(axis=0)))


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
