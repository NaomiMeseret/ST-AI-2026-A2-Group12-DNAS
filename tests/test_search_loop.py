"""Tests for src/search.py (owner of the code: Rahel). interfaces.md Section 7.

Uses FakeEvaluator, so no benchmark file is needed. Assumes run_nsga2 returns
a dict with keys "population", "objectives", "n_unique" and "stopped_by"
(to be confirmed with Rahel).
"""
import numpy as np
import pytest

from tests.helpers import FakeEvaluator, RecordingLogger, require

is_valid, to_index, make_rngs, initial_population = require(
    "src.representation", "is_valid", "to_index", "make_rngs", "initial_population")
run_nsga2 = require("src.search", "run_nsga2")


def config(**changes):
    cfg = dict(seed=1, variant="main", mu=40, lam=40, max_generations=24, max_unique=1000,
               max_proposals=10000, pc=0.9, pm=1 / 6, mutation_enabled=True)
    cfg.update(changes)
    return cfg


def run(cfg):
    ev = FakeEvaluator(to_index, is_valid)
    result = run_nsga2(cfg, ev, make_rngs(cfg["seed"]), RecordingLogger())
    return result, ev


@pytest.fixture(scope="module")
def full_run():
    return run(config())


def test_full_run_never_exceeds_1000_unique(full_run):
    result, ev = full_run
    assert ev.n_unique() <= 1000
    assert result["n_unique"] == ev.n_unique()


def test_full_run_stop_reason(full_run):
    result, ev = full_run
    assert result["stopped_by"] in {"max_unique", "max_generations", "safeguard"}
    if ev.n_unique() == 1000:
        assert result["stopped_by"] == "max_unique"   # budget has priority when both limits coincide


def test_final_population_shape(full_run):
    result, _ = full_run
    P, F = np.asarray(result["population"]), np.asarray(result["objectives"])
    assert P.shape == (40, 6) and F.shape == (40, 2)
    assert all(is_valid(tuple(r)) for r in P)


def test_first_40_evaluations_are_the_initial_population(full_run):
    _, ev = full_run
    expected = {tuple(int(v) for v in r) for r in initial_population(make_rngs(1).init, 40)}
    assert set(ev.order[:40]) == expected


def test_small_budget_stops_at_max_unique():
    result, ev = run(config(max_unique=100))
    assert ev.n_unique() == 100
    assert result["stopped_by"] == "max_unique"


def test_proposal_safeguard_stops_the_run():
    result, ev = run(config(max_proposals=60))
    assert result["stopped_by"] == "safeguard"
    assert ev.n_unique() <= 60


def test_main_and_mutation_off_start_from_identical_population():
    _, ev_main = run(config(seed=5))
    _, ev_off = run(config(seed=5, variant="mutation_off", mutation_enabled=False))
    assert set(ev_main.order[:40]) == set(ev_off.order[:40])


def test_mutation_off_run_completes_within_limits():
    result, ev = run(config(seed=5, variant="mutation_off", mutation_enabled=False))
    assert ev.n_unique() <= 1000
    assert result["stopped_by"] in {"max_unique", "max_generations", "safeguard"}
