import numpy as np
import pytest

from src.baselines import run_moead, run_random_search, run_regularized_evolution, run_zc_rank
from src.representation import SPACE_SIZE, make_rngs
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def invoke(method, configured_cache, evaluator):
    rngs, logger = make_rngs(3), ListLogger()
    if method == "nsga2":
        variant = "main" if configured_cache else "cache_off"
        config = {
            "seed": 3, "variant": variant, "mu": 4, "lam": 4,
            "max_generations": 0, "max_unique": 4, "max_proposals": 8,
            "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
            "genotype_aware_selection": False, "repair_enabled": False,
            "cache_enabled": configured_cache,
        }
        return run_nsga2(config, evaluator, rngs, logger)

    if method == "random_search":
        runner = run_random_search
        config = {"seed": 3, "variant": method, "mu": 4,
                  "max_unique": 4, "max_proposals": 8}
    elif method == "rea":
        runner = run_regularized_evolution
        config = {"seed": 3, "variant": method, "mu": 4,
                  "max_unique": 4, "max_proposals": 8}
    elif method == "zc_rank":
        runner = run_zc_rank
        config = {"seed": 3, "variant": method, "mu": 4, "n_scored": 4,
                  "max_unique": 4, "max_proposals": 8}
    else:
        config = {"seed": 3, "variant": "moead", "n_weights": 4,
                  "neighbourhood": 2, "max_generations": 0,
                  "max_unique": 4, "max_proposals": 8}
        config["cache_enabled"] = configured_cache
        return run_moead(config, evaluator, rngs, logger)

    config["cache_enabled"] = configured_cache
    if method == "zc_rank":
        return runner(config, evaluator, rngs, logger, np.zeros(SPACE_SIZE))
    return runner(config, evaluator, rngs, logger)


@pytest.mark.parametrize("method", ["nsga2", "random_search", "rea", "zc_rank", "moead"])
@pytest.mark.parametrize("configured_cache,evaluator_cache", [(False, True), (True, False)])
def test_search_entry_points_reject_cache_mode_mismatches(
    method, configured_cache, evaluator_cache
):
    evaluator = CountingEvaluator(cache_enabled=evaluator_cache)
    with pytest.raises(ValueError, match="does not match"):
        invoke(method, configured_cache, evaluator)
    assert evaluator.n_calls() == evaluator.n_unique() == 0
