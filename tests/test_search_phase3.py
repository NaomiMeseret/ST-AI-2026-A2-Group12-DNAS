"""A4 integration of the archive and Naomi's constrained selection API."""
import numpy as np
import pytest

from src.archive import ClassBudgetWrapper
from src.search import run_nsga2
from src.selection.constrained_environmental import constrained_environmental_selection
from src.representation import make_rngs
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def test_constrained_environmental_selection_prefers_feasible_then_crowding():
    objectives = np.asarray([[9, 9], [0, 0], [1, 8], [8, 1]], dtype=float)
    violations = np.asarray([0.2, 0.0, 0.0, 0.0])
    selected, ranks, _ = constrained_environmental_selection(objectives, violations, 2)
    assert selected.tolist() == [1, 2]
    assert ranks.tolist() == [2, 0, 1, 1]


def test_hashoff_cdp_off_matches_phase2_trajectory_and_random_streams():
    config = {
        "seed": 5, "variant": "main", "mu": 12, "lam": 10,
        "max_generations": 3, "max_unique": 70, "max_proposals": 500,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": True, "cache_enabled": True,
        "hash_dedup": False, "class_wrapper": False, "cdp_enabled": False,
        "latency_cap": 0.001,
    }
    rng_old, rng_new = make_rngs(5), make_rngs(5)
    log_old, log_new = ListLogger(), ListLogger()
    old = run_nsga2(config, CountingEvaluator(), rng_old, log_old)
    new = run_nsga2(config, CountingEvaluator(), rng_new, log_new)
    old_populations = [r["population"] for r in log_old.records
                       if r.get("generation", 0) > 0]
    new_populations = [r["population"] for r in log_new.records
                       if r.get("generation", 0) > 0]
    assert old_populations == new_populations
    assert old["history"] == new["history"]
    assert old["total_proposals"] == new["total_proposals"]
    for name in ("init", "variation", "selection", "repair"):
        assert getattr(rng_old, name).bit_generator.state == getattr(rng_new, name).bit_generator.state


@pytest.mark.parametrize("seed", range(30))
def test_hash_dedup_and_mock_latency_cdp_respect_budget(seed):
    config = {
        "seed": seed, "variant": "main", "mu": 10, "lam": 8,
        "max_generations": 3, "max_unique": 30, "max_proposals": 200,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": True, "cache_enabled": True,
        "hash_dedup": True, "class_wrapper": True,
        "cdp_enabled": True, "latency_cap": 12.0,
    }
    wrapper = ClassBudgetWrapper(CountingEvaluator(), 30, mode="class", max_raw_proposals=200)
    logger = ListLogger()
    result = run_nsga2(
        config, wrapper, make_rngs(seed), logger,
        latency_fn=lambda arch: float(sum(arch)),
    )
    assert result["achieved_unique"] <= 30
    assert wrapper.n_unique() == wrapper.n_calls()
    assert result["archive"]["unique_evaluations"] == wrapper.n_unique()
    assert all(row["cdp_enabled"] for row in logger.records if "generation" in row)
    wrapper.check_identities()
