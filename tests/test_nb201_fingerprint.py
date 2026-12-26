"""Small trajectory fingerprint gate for NB201 shared-code changes.

Refresh only with an explicit team-approved baseline change. The baseline
omits commit metadata and covers populations, objective values, proposals,
accounting, evaluator calls, and the final state of every RNG stream.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.representation import make_rngs
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


EXPECTED_PATH = Path(__file__).parent / "reference" / "nb201_adapter_fingerprint.json"
VARIANTS = {
    "main": {"variant": "main", "mutation_enabled": True, "pc": 0.9,
             "repair_enabled": True, "cache_enabled": True, "genotype_aware_selection": False},
    "mutation_off": {"variant": "mutation_off", "mutation_enabled": False, "pc": 0.9,
                      "repair_enabled": True, "cache_enabled": True, "genotype_aware_selection": False},
    "crossover_off": {"variant": "crossover_off", "mutation_enabled": True, "pc": 0.0,
                       "repair_enabled": True, "cache_enabled": True, "genotype_aware_selection": False},
    "cache_off": {"variant": "cache_off", "mutation_enabled": True, "pc": 0.9,
                   "repair_enabled": True, "cache_enabled": False, "genotype_aware_selection": False},
    "no_repair": {"variant": "no_repair", "mutation_enabled": True, "pc": 0.9,
                   "repair_enabled": False, "cache_enabled": True, "genotype_aware_selection": False},
    "diversity": {"variant": "diversity", "mutation_enabled": True, "pc": 0.9,
                   "repair_enabled": True, "cache_enabled": True, "genotype_aware_selection": True},
}


def _json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def trajectory_fingerprint(variant: str, seed: int) -> str:
    settings = VARIANTS[variant]
    config = {"seed": seed, "mu": 12, "lam": 12, "max_generations": 6,
              "max_unique": 60, "max_proposals": 200, "pm": 1 / 6, **settings}
    rngs = make_rngs(seed)
    logger = ListLogger()
    evaluator = CountingEvaluator(cache_enabled=settings["cache_enabled"])
    final = run_nsga2(config, evaluator, rngs, logger)
    records = [{key: value for key, value in row.items()
                if key not in ("commit", "tested_commit")} for row in logger.records]
    rng_state = {name: getattr(rngs, name).bit_generator.state
                 for name in ("init", "variation", "selection", "repair")}
    state = {"records": records, "final": final,
             "evaluated": evaluator.evaluated, "rng": rng_state}
    payload = json.dumps(state, sort_keys=True, separators=(",", ":"),
                         default=_json_default).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize("variant", tuple(VARIANTS))
@pytest.mark.parametrize("seed", range(5))
def test_nb201_trajectory_matches_pre_adapter_fingerprint(variant, seed):
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    assert trajectory_fingerprint(variant, seed) == expected[f"{variant}/{seed}"]
