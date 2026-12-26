"""Main comparison uses exact encodings; hashing study keeps separate rules."""
import json
from pathlib import Path

import numpy as np
import pytest

import src.search as search
from experiments.run_nsga2 import nsga2_run_config
from src.hashing import canonical_hash
from src.representation import make_rngs
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cifar10", "cifar100", "ImageNet16-120")


@pytest.mark.parametrize("dataset", DATASETS)
def test_main_configuration_uses_encoding_budget(dataset):
    cfg = json.loads((ROOT / "configs/components" / dataset / "nsga2_full.json").read_text())
    assert cfg["seeds"] == list(range(30))
    assert cfg["max_unique"] == 1000
    assert cfg["repair_enabled"] is True
    assert cfg["cache_enabled"] is True
    assert cfg["hash_dedup"] is False
    assert cfg["class_wrapper"] is False
    run_cfg = nsga2_run_config(cfg, 0)
    assert run_cfg["hash_dedup"] is run_cfg["class_wrapper"] is False


def test_equivalent_encodings_are_charged_separately_but_exact_repeats_are_cached(monkeypatch):
    first, alias = (0, 0, 0, 1, 0, 0), (0, 0, 0, 1, 0, 1)
    assert first != alias and canonical_hash(first) == canonical_hash(alias)
    cfg = json.loads((ROOT / "configs/components/cifar10/nsga2_full.json").read_text())
    run_cfg = nsga2_run_config(cfg, 0)
    run_cfg.update(mu=2, lam=2, max_unique=2, max_generations=0)

    def initial_rows(rng, n, *, hash_dedup):
        assert n == 2 and hash_dedup is False
        return np.asarray([first, alias], dtype=np.int64)

    monkeypatch.setattr(search, "initial_population_classes", initial_rows)
    evaluator, logger = CountingEvaluator(), ListLogger()
    result = search.run_nsga2(run_cfg, evaluator, make_rngs(0), logger)
    assert result["achieved_unique"] == evaluator.n_unique() == evaluator.n_calls() == 2
    assert "archive" not in result
    assert evaluator.is_cached(first) and evaluator.is_cached(alias)
    evaluator.evaluate(first)
    assert evaluator.n_unique() == evaluator.n_calls() == 2


def test_hash_study_keeps_separate_accounting():
    configs = [json.loads((ROOT / f"configs/hash_comparison/hash_{arm}.json").read_text())
               for arm in ("off", "on")]
    for cfg in configs:
        assert cfg["seeds"] == list(range(30))
        assert cfg["max_unique"] == 1000
        assert cfg["class_wrapper"] is True
        assert cfg["cache_enabled"] is True
    assert [cfg["hash_dedup"] for cfg in configs] == [False, True]
