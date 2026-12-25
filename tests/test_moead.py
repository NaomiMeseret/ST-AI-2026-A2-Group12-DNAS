"""Tests for the MOEA/D baseline (src/baselines/moead.py)."""
import ast
import inspect

import numpy as np
import pytest
from unittest.mock import patch

from src.baselines import moead
from src.baselines.moead import (
    WEIGHT_FLOOR,
    neighbourhoods,
    process_proposal,
    run_moead,
    scale,
    tchebycheff,
    validated_config,
    weight_vectors,
)
from src.representation import initial_population, is_connected, is_valid, make_rngs
from tests.helpers import FakeEvaluator, ListLogger
from tests.fakes import CountingEvaluator


def run(seed=0, evaluator=None, **overrides):
    evaluator = evaluator or FakeEvaluator()
    logger = ListLogger()
    result = run_moead({"seed": seed, **overrides}, evaluator, make_rngs(seed), logger)
    return result, evaluator, logger


# --------------------------------------------------------------------------
# Weight vectors and neighbourhoods
# --------------------------------------------------------------------------
def test_weight_vectors_are_evenly_spaced_and_sum_to_one():
    w = weight_vectors(40)
    assert w.shape == (40, 2)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.allclose(w[0], [0.0, 1.0])
    assert np.allclose(w[-1], [1.0, 0.0])
    assert np.allclose(np.diff(w[:, 0]), 1 / 39)


def test_neighbourhoods_are_the_closest_weights_including_self():
    nb = neighbourhoods(weight_vectors(40), 5)
    assert nb.shape == (40, 5)
    assert all(nb[i, 0] == i for i in range(40))
    assert set(nb[0]) == {0, 1, 2, 3, 4}
    assert set(nb[20]) == {18, 19, 20, 21, 22}
    assert set(nb[39]) == {35, 36, 37, 38, 39}


# --------------------------------------------------------------------------
# Hand-worked Tchebycheff example
# --------------------------------------------------------------------------
def test_scaling_matches_hand_calculation():
    # ideal (0.1, 10), upper (0.5, 90): f = (0.3, 50) -> (0.2/0.4, 40/80) = (0.5, 0.5)
    out = scale([0.3, 50.0], np.array([0.1, 10.0]), np.array([0.5, 90.0]))
    assert np.allclose(out, [0.5, 0.5])


def test_scaling_with_zero_range_does_not_divide_by_zero():
    out = scale([0.3, 50.0], np.array([0.3, 10.0]), np.array([0.3, 90.0]))
    assert np.allclose(out, [0.0, 0.5])


def test_tchebycheff_matches_hand_calculation():
    # w = (0.25, 0.75), f = (0.4, 0.2): max(0.25*0.4, 0.75*0.2) = max(0.10, 0.15) = 0.15
    assert tchebycheff([0.4, 0.2], [0.25, 0.75]) == pytest.approx(0.15)
    # w = (0.5, 0.5): a = (0.2, 0.6) -> 0.30, b = (0.4, 0.4) -> 0.20, so b is better
    assert tchebycheff([0.2, 0.6], [0.5, 0.5]) == pytest.approx(0.30)
    assert tchebycheff([0.4, 0.4], [0.5, 0.5]) == pytest.approx(0.20)


def test_tchebycheff_boundary_weight_uses_the_floor():
    # w = (0, 1): the first objective still counts with the floor weight
    assert tchebycheff([1.0, 0.0], [0.0, 1.0]) == pytest.approx(WEIGHT_FLOOR)


# --------------------------------------------------------------------------
# Budget, determinism and fairness
# --------------------------------------------------------------------------
def test_stops_at_exactly_the_unique_budget():
    result, evaluator, _ = run(seed=0)
    assert result["achieved_unique"] == 1000
    assert evaluator.n_unique() == 1000
    assert result["stopped_by"] == "max_unique"
    assert result["generations_completed"] == 24


def test_smaller_budget_is_respected():
    result, evaluator, _ = run(seed=1, max_unique=500)
    assert evaluator.n_unique() == 500
    assert result["stopped_by"] == "max_unique"


def test_cache_off_budget_uses_calls_and_allows_repeated_architectures():
    evaluator = CountingEvaluator(cache_enabled=False)
    logger = ListLogger()
    with patch("src.baselines.moead.mutate", side_effect=lambda arch, *a, **k: arch):
        result = run_moead(
            {"seed": 12, "n_weights": 10, "neighbourhood": 5,
             "max_unique": 20, "max_proposals": 40, "max_generations": 24,
             "pc": 0.0, "cache_enabled": False},
            evaluator, make_rngs(12), logger,
        )
    assert result["n_calls"] == evaluator.n_calls() == 20
    assert result["achieved_unique"] == evaluator.n_unique() == 10
    assert result["stopped_by"] == "max_calls"
    assert len(result["history"]) == 20


def test_default_run_uses_shared_repair_and_logs_its_counters():
    result, evaluator, _ = run(seed=0, n_weights=10, neighbourhood=5,
                               max_unique=50, max_generations=3)
    assert result["n_infeasible"] > 0
    assert result["n_repaired"] + result["n_repair_failed"] == result["n_infeasible"]
    assert result["n_repair_failed"] == 0
    assert all(is_connected(arch) for arch, _, _ in result["history"][10:])


def test_default_run_with_repair_off_rejects_disconnected_proposals():
    result, evaluator, _ = run(seed=0, n_weights=10, neighbourhood=5,
                               max_unique=50, max_generations=3, repair_enabled=False)
    assert result["n_infeasible"] > 0
    assert result["n_repaired"] == result["n_repair_failed"] == 0
    assert all(is_connected(arch) for arch, _, _ in result["history"][10:])


def test_history_holds_every_evaluation_once_in_order():
    result, evaluator, _ = run(seed=2)
    archs = [h[0] for h in result["history"]]
    assert len(archs) == evaluator.n_unique()
    assert len(set(archs)) == len(archs)
    assert all(is_valid(a) for a in archs)


def test_same_seed_gives_same_run_and_different_seeds_differ():
    a, _, _ = run(seed=3)
    b, _, _ = run(seed=3)
    c, _, _ = run(seed=4)
    assert a["history"] == b["history"]
    assert a["history"] != c["history"]


def test_starts_from_the_same_population_as_nsga2():
    for seed in (0, 7, 29):
        expected = initial_population(make_rngs(seed).init, 40)
        result, _, logger = run(seed=seed, max_unique=40, max_generations=0)
        first = [tuple(int(v) for v in row) for row in expected]
        assert [h[0] for h in result["history"][:40]] == first
        assert logger.records[0]["initial_population_hash"]


def test_ideal_point_is_the_minimum_over_everything_evaluated():
    result, _, _ = run(seed=5)
    f = np.array([[h[1], h[2]] for h in result["history"]])
    assert np.allclose(result["ideal_point"], f.min(axis=0))


def test_population_members_were_all_evaluated():
    result, _, _ = run(seed=6)
    seen = {h[0]: (h[1], h[2]) for h in result["history"]}
    for x, f in zip(result["population"], result["objectives"]):
        arch = tuple(int(v) for v in x)
        assert arch in seen
        assert np.allclose(seen[arch], f)


def test_safeguard_stops_the_run_and_is_reported():
    result, _, logger = run(seed=0, max_proposals=100)
    assert result["stopped_by"] == "safeguard"
    assert result["total_proposals"] <= 100
    assert logger.records[-1]["stopped_by"] == "safeguard"


# --------------------------------------------------------------------------
# Proposal processing
# --------------------------------------------------------------------------
def test_default_processing_rejects_invalid_and_duplicates():
    ev = FakeEvaluator()
    ev.evaluate((0, 1, 2, 3, 4, 0))
    assert process_proposal((0, 1, 2, 3, 4, 5), ev) == ("invalid", None)
    assert process_proposal((0, 1, 2, 3, 4, 0), ev) == ("duplicate", None)
    assert process_proposal((1, 1, 1, 1, 1, 1), ev) == ("accepted", (1, 1, 1, 1, 1, 1))


def test_custom_process_function_is_used_and_rejections_are_never_evaluated():
    rejected = []

    def reject_all_zero_first_edge(child, evaluator):
        status, arch = process_proposal(child, evaluator)
        if status == "accepted" and arch[0] == 0:
            rejected.append(arch)
            return "infeasible", None
        return status, arch

    evaluator = FakeEvaluator()
    result = run_moead({"seed": 8}, evaluator, make_rngs(8), ListLogger(),
                       process_fn=reject_all_zero_first_edge)
    evaluated_after_start = [h[0] for h in result["history"][40:]]
    assert rejected
    assert result["n_rejected_other"] >= len(rejected)
    assert all(a[0] != 0 for a in evaluated_after_start)


# --------------------------------------------------------------------------
# Never reads the exact front
# --------------------------------------------------------------------------
def test_module_does_not_use_the_exact_front_or_benchmark_bounds():
    tree = ast.parse(inspect.getsource(moead))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    # Only numpy, typing helpers and the project's own search components.
    assert all(
        name.split(".")[0] in {"__future__", "collections", "numpy"}
        or name.startswith(("src.operators", "src.proposal", "src.representation", "src.search",
                            "src.baselines.moead_shared", "common"))
        for name in imported
    ), imported
    # No file access and no exact-front data in the code.
    calls = {node.func.id for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "open" not in calls
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not {n for n in names if "exact" in n.lower() or "exhaustive" in n.lower()}


def test_uses_only_the_documented_evaluator_methods():
    class StrictEvaluator:
        def __init__(self):
            self._inner = FakeEvaluator()
            self.cache_enabled = True
            self.cache_enabled = True

        def evaluate(self, x):
            return self._inner.evaluate(x)

        def is_cached(self, x):
            return self._inner.is_cached(x)

        def n_unique(self):
            return self._inner.n_unique()

    result = run_moead({"seed": 9}, StrictEvaluator(), make_rngs(9), ListLogger())
    assert result["achieved_unique"] == 1000


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [
    {},
    {"seed": -1},
    {"seed": 0, "neighbourhood": 1},
    {"seed": 0, "neighbourhood": 41},
    {"seed": 0, "max_unique": 10},
    {"seed": 0, "pc": 1.5},
])
def test_invalid_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        validated_config(bad)


def test_requires_a_fresh_evaluator():
    ev = FakeEvaluator()
    ev.evaluate((0, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError):
        run_moead({"seed": 0}, ev, make_rngs(0), ListLogger())
