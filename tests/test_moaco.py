"""A7 MOACO operators and main-search integration tests."""
import numpy as np
import pytest

from src.archive import ClassBudgetWrapper
from src.operators.moaco import (
    ant_construction_probabilities,
    construct_ant,
    initialize_pheromones,
    moaco_offspring_count,
    update_pheromones,
)
from src.representation import is_valid, make_rngs
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def _config(seed=0, **overrides):
    cfg = {
        "seed": seed, "variant": "main", "mu": 10, "lam": 10,
        "max_generations": 1, "max_unique": 30, "max_proposals": 200,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": True, "cache_enabled": True,
        "hash_dedup": True, "class_wrapper": True, "moaco_enabled": True,
        "moaco_gamma": 0.3, "moaco_alpha": 1.0, "moaco_beta": 0.0,
        "moaco_tau0": 1.0, "moaco_rho": 0.1, "moaco_tau_min": 1e-6,
    }
    return {**cfg, **overrides}


def test_pheromone_matrix_shape_and_initialization():
    tau = initialize_pheromones()
    assert tau.shape == (6, 5)
    assert np.array_equal(tau, np.ones((6, 5)))
    assert np.all(initialize_pheromones(0.25) == 0.25)


def test_ant_probabilities_are_row_normalized_and_follow_pheromones():
    tau = np.ones((6, 5), dtype=float)
    tau[0] = [1, 2, 3, 4, 5]
    probs = ant_construction_probabilities(tau, alpha=1.0, beta=0.0)
    assert probs.shape == (6, 5)
    assert np.all(probs >= 0) and np.all(probs <= 1)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[0], np.asarray([1, 2, 3, 4, 5]) / 15)
    assert np.allclose(probs[1:], 0.2)


def test_ant_construction_returns_a_six_edge_valid_encoding():
    tau = initialize_pheromones()
    for seed in range(20):
        arch = construct_ant(tau, make_rngs(seed).variation)
        assert len(arch) == 6
        assert is_valid(arch)


def test_pheromone_update_evaporates_and_reinforces_from_front_only():
    tau = initialize_pheromones()
    front = np.asarray([
        (0, 1, 2, 3, 4, 1),
        (1, 1, 0, 3, 4, 1),
    ], dtype=np.int64)
    new = update_pheromones(tau, front, rho=0.1, tau_min=1e-6)
    assert new[0, 0] == pytest.approx(1.4)
    assert new[0, 1] == pytest.approx(1.4)
    assert new[0, 2] == pytest.approx(0.9)
    assert new[1, 1] == pytest.approx(1.9)
    assert new[1, 0] == pytest.approx(0.9)
    assert np.all(new >= 1e-6)


def test_empty_front_evaporates_without_reinforcement_and_respects_lower_bound():
    tau = initialize_pheromones(1.0)
    once = update_pheromones(tau, [], rho=0.1, tau_min=1e-6)
    assert np.allclose(once, 0.9)
    zeroed = update_pheromones(tau, [], rho=1.0, tau_min=1e-6)
    assert np.all(zeroed == 1e-6)


@pytest.mark.parametrize("lam,gamma,expected", [
    (40, 0.3, 12), (17, 0.3, 5), (10, 0.0, 0), (10, 1.0, 10),
])
def test_moaco_offspring_share_uses_floor(lam, gamma, expected):
    assert moaco_offspring_count(lam, gamma) == expected


def test_main_search_allocates_exact_ant_and_other_proposal_slots():
    cfg = _config(lam=10, moaco_gamma=0.3)
    archive = ClassBudgetWrapper(CountingEvaluator(), cfg["max_unique"], mode="class",
                                 max_raw_proposals=cfg["max_proposals"])
    logger = ListLogger()
    result = run_nsga2(cfg, archive, make_rngs(cfg["seed"]), logger)
    generation = next(r for r in logger.records if r.get("generation") == 1)
    assert generation["moaco_offspring_target"] == 3
    assert generation["moaco_proposals"] == 3
    assert generation["other_proposals"] == 7
    assert result["achieved_unique"] <= cfg["max_unique"]
    archive.check_identities()
    assert archive.n_unique() == len(archive.archived_classes())


def test_main_search_budget_still_limits_moaco_evaluations():
    cfg = _config(mu=10, lam=12, max_unique=12, max_proposals=100, max_generations=2)
    archive = ClassBudgetWrapper(CountingEvaluator(), cfg["max_unique"], mode="class",
                                 max_raw_proposals=cfg["max_proposals"])
    result = run_nsga2(cfg, archive, make_rngs(cfg["seed"]), ListLogger())
    assert result["achieved_unique"] <= 12
    assert archive.n_calls() <= 12
    archive.check_identities()


def test_moaco_disabled_preserves_existing_search_trajectory_and_rngs():
    base = _config(moaco_enabled=False, hash_dedup=False, class_wrapper=False,
                   max_generations=2, lam=8)
    base.pop("moaco_gamma")
    base.pop("moaco_alpha")
    base.pop("moaco_beta")
    base.pop("moaco_tau0")
    base.pop("moaco_rho")
    base.pop("moaco_tau_min")
    legacy = dict(base)
    legacy.pop("moaco_enabled")
    old_rngs, new_rngs = make_rngs(0), make_rngs(0)
    old_logger, new_logger = ListLogger(), ListLogger()
    old_result = run_nsga2(legacy, CountingEvaluator(), old_rngs, old_logger)
    new_result = run_nsga2(base, CountingEvaluator(), new_rngs, new_logger)
    old_gens = [r["population"] for r in old_logger.records if "generation" in r]
    new_gens = [r["population"] for r in new_logger.records if "generation" in r]
    assert old_gens == new_gens
    assert old_result["history"] == new_result["history"]
    for name in ("init", "variation", "selection", "repair"):
        assert getattr(old_rngs, name).bit_generator.state == getattr(new_rngs, name).bit_generator.state


def test_moaco_requires_cache_for_duplicate_prevention():
    cfg = _config(hash_dedup=False, class_wrapper=False, cache_enabled=False)
    with pytest.raises(ValueError, match="cache_enabled"):
        run_nsga2(cfg, CountingEvaluator(), make_rngs(0), ListLogger())
