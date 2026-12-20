"""T8: cache-off and crossover-off switches."""
import numpy as np
import pytest
from unittest.mock import patch

from src.operators import crossover
from src.representation import make_rngs
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def cfg(**kw):
    base = dict(seed=3, variant="main", mu=10, lam=10, max_generations=24, max_unique=100,
                max_proposals=10000, pc=0.9, pm=1 / 6, mutation_enabled=True)
    base.update(kw)
    return base


def go(config, cache_enabled=True):
    ev, lg = CountingEvaluator(cache_enabled=cache_enabled), ListLogger()
    out = run_nsga2(config, ev, make_rngs(config["seed"]), lg)
    return out, ev, lg.records


def test_cache_off_stops_at_exactly_the_call_budget():
    out, ev, _ = go(cfg(variant="cache_off", cache_enabled=False), cache_enabled=False)
    assert ev.n_calls() == out["n_calls"] == 100
    assert out["stopped_by"] == "max_calls"
    assert out["n_duplicates"] == 0
    assert out["achieved_unique"] <= 100 and len(out["history"]["index"]) == 100


def no_variation():
    """Children equal their parents: crossover pc=0 and mutation patched to identity."""
    return patch("src.search.mutate", side_effect=lambda child, *a, **k: child)


def test_cache_off_re_evaluates_duplicates_that_cache_on_rejects():
    with no_variation():
        off, ev_off, _ = go(cfg(variant="cache_off", cache_enabled=False, pc=0.0), cache_enabled=False)
        on, ev_on, _ = go(cfg(pc=0.0))
    assert off["n_calls"] == 100 and off["achieved_unique"] == 10
    assert off["stopped_by"] == "max_calls" and off["n_duplicates"] == 0
    assert on["achieved_unique"] == 10 and on["stopped_by"] == "safeguard"
    assert on["n_duplicates"] > 0 and on["n_calls"] == 10


def test_cache_on_budget_counts_unique_architectures():
    out, ev, _ = go(cfg())
    assert out["achieved_unique"] == ev.n_unique() == 100 and out["stopped_by"] == "max_unique"


def test_cache_off_logs_calls_and_unique_separately():
    with no_variation():
        out, ev, records = go(cfg(variant="cache_off", cache_enabled=False, pc=0.0), cache_enabled=False)
    generations = [r for r in records if "generation" in r]
    assert all("n_calls" in g and "n_unique" in g for g in generations)
    assert generations[-1]["n_calls"] == 100 and generations[-1]["n_unique"] == 10


def test_variant_and_switches_must_agree():
    ev = CountingEvaluator
    with pytest.raises(ValueError):
        run_nsga2(cfg(variant="cache_off"), ev(), make_rngs(3), ListLogger())            # cache still on
    with pytest.raises(ValueError):
        run_nsga2(cfg(cache_enabled=False), ev(False), make_rngs(3), ListLogger())       # not labelled cache_off
    with pytest.raises(ValueError):
        run_nsga2(cfg(variant="crossover_off", pc=0.9), ev(), make_rngs(3), ListLogger())
    with pytest.raises(ValueError):
        run_nsga2(cfg(variant="no_repair", repair_enabled=True), ev(), make_rngs(3), ListLogger())


def test_crossover_with_pc_zero_returns_the_parents_unchanged():
    p1, p2 = (0, 1, 2, 3, 4, 0), (4, 3, 2, 1, 0, 4)
    rng = np.random.default_rng(9)
    assert crossover(p1, p2, rng, pc=0.0) == (p1, p2)
    ref = np.random.default_rng(9)
    ref.random()                                           # the single pc draw
    assert rng.bit_generator.state == ref.bit_generator.state   # nothing else was drawn


def test_crossover_off_children_are_the_parents_before_mutation():
    seen = []

    def identity(child, *a, **k):
        seen.append(child)
        return child

    with patch("src.search.mutate", side_effect=identity):
        out, ev, _ = go(cfg(variant="crossover_off", pc=0.0, max_unique=30))
    population_parents = set(out["history"]["index"][:10])
    from src.representation import to_index
    first_gen = {to_index(c) for c in seen[:10]}
    assert len(seen) >= 10 and first_gen <= population_parents   # generation-1 children are initial parents


def test_crossover_off_still_runs_and_keeps_the_same_initial_population():
    main, _, rm = go(cfg())
    off, _, ro = go(cfg(variant="crossover_off", pc=0.0))
    assert rm[0]["initial_population_hash"] == ro[0]["initial_population_hash"]
    assert off["achieved_unique"] > 10
