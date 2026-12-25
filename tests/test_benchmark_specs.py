import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.benchmarks.spec import evoxbench_spec, nb201_spec, nb301_spec
from src.archive import ClassBudgetWrapper, check_identities
from src.baselines.common import class_budget_adapter
from src.baselines.random_search import run_random_search
from src.baselines.regularized_evolution import run_regularized_evolution
from src.representation import make_rngs
from src.search import run_nsga2, run_nsga_net_lite
from tests.helpers import ListLogger


class FakeEvaluator:
    cache_enabled = True

    def __init__(self):
        self.values = {}

    def evaluate(self, arch):
        key = tuple(map(int, arch))
        if key not in self.values:
            vals = np.asarray(key, dtype=float)
            self.values[key] = (float(vals.sum()), float(np.square(vals).sum()))
        return self.values[key]

    def is_cached(self, arch):
        return tuple(map(int, arch)) in self.values

    def n_unique(self):
        return len(self.values)

    def n_calls(self):
        return len(self.values)

    def n_trials(self, arch):
        return 1


def cfg(budget):
    return {"seed": 7, "variant": "main", "mu": 20, "lam": 20,
            "max_generations": 100, "max_unique": budget,
            "max_proposals": budget * 8, "pc": 0.9, "pm": 0.2,
            "mutation_enabled": True, "genotype_aware_selection": False,
            "repair_enabled": True, "cache_enabled": True}


@pytest.mark.parametrize("factory", [nb201_spec, nb301_spec, evoxbench_spec])
@pytest.mark.parametrize("budget", [100, 1000])
@pytest.mark.parametrize("seed", [0, 1])
def test_spec_nsga2_budget_identity_and_determinism(factory, budget, seed):
    spec = factory()

    def run():
        config = {**cfg(budget), "seed": seed}
        base = FakeEvaluator()
        mode = "class" if spec.class_hash_verified else "encoding"
        evaluator, logger = ClassBudgetWrapper(base, budget, mode=mode, spec=spec), ListLogger()
        result = run_nsga2(config, evaluator, make_rngs(seed), logger, spec=spec)
        assert result["achieved_unique"] == budget
        assert result["n_calls"] == budget
        assert len(result["history"]["f1"]) == result["n_calls"]
        assert result["population"].shape == (config["mu"], *spec.shape)
        assert np.isfinite(result["objectives"]).all()
        assert all(spec.is_valid(row) for row in result["population"])
        check_identities(evaluator)
        return result, logger.records

    one, records_one = run()
    two, records_two = run()
    np.testing.assert_array_equal(one["population"], two["population"])
    np.testing.assert_array_equal(one["objectives"], two["objectives"])
    assert one["history"] == two["history"]
    assert json.dumps(records_one, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x,
                      sort_keys=True) == json.dumps(
        records_two, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x,
        sort_keys=True)


def test_nb201_spec_keeps_legacy_default_path_identical():
    config = {**cfg(100), "seed": 19}

    def run(spec):
        evaluator, logger = FakeEvaluator(), ListLogger()
        result = run_nsga2(config, evaluator, make_rngs(19), logger, spec=spec)
        return result, logger.records

    default, default_records = run(None)
    adapted, adapted_records = run(nb201_spec())
    np.testing.assert_array_equal(default["population"], adapted["population"])
    np.testing.assert_array_equal(default["objectives"], adapted["objectives"])
    assert default["history"] == adapted["history"]
    assert default_records == adapted_records


@pytest.mark.parametrize("factory", [nb201_spec, nb301_spec, evoxbench_spec])
def test_spec_bit_codec_roundtrips_and_preserves_validity(factory):
    spec = factory()
    rngs = make_rngs(44)
    arch = spec.random_architecture(rngs.init)
    bits = spec.encode_bits(arch)
    assert set(np.unique(bits)).issubset({0, 1})
    assert spec.decode_bits(bits) == spec.as_arch(arch)
    decoded = spec.decode_bits(np.zeros_like(bits))
    assert spec.is_valid(decoded)


def test_nsga_net_decoder_does_not_call_spec_repair():
    spec = replace(nb301_spec(), repair_fn=lambda *_: (_ for _ in ()).throw(AssertionError("repair called")))
    arch = spec.random_architecture(make_rngs(2).init)
    assert spec.decode_bits(spec.encode_bits(arch)) == arch


def test_phase3_options_cannot_bypass_non_nb201_spec_routing():
    with pytest.raises(ValueError, match="Phase 3.*only for NAS-Bench-201"):
        run_nsga2({**cfg(100), "moaco_enabled": False}, FakeEvaluator(),
                  make_rngs(0), ListLogger(), spec=nb301_spec())


@pytest.mark.parametrize("enabled", [False, True])
def test_nsga_net_lite_uses_spec_encoding_and_is_reproducible(enabled):
    spec = nb301_spec()

    def run():
        evaluator, logger = FakeEvaluator(), ListLogger()
        result = run_nsga_net_lite(
            cfg(100), evaluator, make_rngs(7), logger,
            spec=spec, exploitation_enabled=enabled,
        )
        assert result["achieved_unique"] == 100
        assert result["n_calls"] == 100
        assert all(spec.is_valid(row) for row in result["population"])
        return result

    one, two = run(), run()
    np.testing.assert_array_equal(one["population"], two["population"])
    np.testing.assert_array_equal(one["objectives"], two["objectives"])
    assert one["history"] == two["history"]


@pytest.mark.parametrize("factory,method", [
    (nb301_spec, run_random_search), (evoxbench_spec, run_random_search),
    (nb301_spec, run_regularized_evolution), (evoxbench_spec, run_regularized_evolution),
])
def test_random_and_rea_are_spec_aware(factory, method):
    spec = factory()
    config = {"seed": 3, "variant": "random_search" if method is run_random_search else "rea",
              "mu": 20, "max_unique": 100, "max_proposals": 500,
              "pm": spec.default_pm, "repair_enabled": False, "cache_enabled": True}
    evaluator = class_budget_adapter(FakeEvaluator(), config, spec=spec)
    result = method(config, evaluator, make_rngs(3), ListLogger(), spec=spec)
    assert result["achieved_unique"] == 100
    assert result["n_calls"] == 100
    assert len(result["history"]["encoding"]) == 100


@pytest.mark.parametrize("benchmark,factory", [
    ("nasbench301", nb301_spec), ("evoxbench", evoxbench_spec),
])
def test_benchmark_nsga_configs_match_shared_protocol(benchmark, factory):
    from src.search import _validated_config

    spec = factory()
    for path in sorted((Path("configs") / benchmark).glob("nsga2_*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        normalized = _validated_config({**config, "seed": 0})
        assert normalized["mu"] == normalized["lam"] == 40
        assert normalized["pc"] == 0.9
        assert normalized["pm"] == spec.default_pm
        assert normalized["cache_enabled"] is True
        assert config["max_unique"] >= normalized["mu"]
        assert config["max_proposals"] >= normalized["mu"]
        assert config["objectives"] == ["validation_error", "flops"] or benchmark == "nasbench301"
