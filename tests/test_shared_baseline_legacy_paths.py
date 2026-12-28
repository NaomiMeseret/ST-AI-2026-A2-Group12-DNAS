"""Regression checks for non-graph baseline callers (no benchmark data)."""
import hashlib
import json

import pytest

from src.archive import ClassBudgetWrapper
from src.baselines import run_random_search, run_regularized_evolution
from src.baselines.common import class_budget_adapter
from src.benchmarks.spec import nb201_spec, nb301_spec, evoxbench_spec
from src.representation import make_rngs
from tests.helpers import ListLogger


class EncodingEvaluator:
    def __init__(self, spec, cache_enabled=True):
        self.spec, self.cache_enabled = spec, cache_enabled
        self.values, self.calls = {}, 0

    def evaluate(self, arch):
        key = tuple(map(int, arch))
        assert self.spec.is_valid(key)
        if key not in self.values or not self.cache_enabled:
            self.calls += 1
        if key not in self.values:
            digest = hashlib.sha256(json.dumps(key).encode()).digest()
            self.values[key] = tuple(int.from_bytes(digest[i:i+4], "big") / 2**32 for i in (0, 4))
        return self.values[key]

    def is_cached(self, arch):
        return self.cache_enabled and tuple(map(int, arch)) in self.values

    def n_unique(self):
        return len(self.values)

    def n_calls(self):
        return self.calls

    def n_trials(self, arch):
        return 1


@pytest.mark.parametrize("factory", [nb201_spec, nb301_spec, evoxbench_spec])
@pytest.mark.parametrize("runner", [run_random_search, run_regularized_evolution])
@pytest.mark.parametrize("cache", [True, False])
def test_default_spec_path_never_automatically_wraps(factory, runner, cache, monkeypatch):
    import src.baselines.random_search as rs
    import src.baselines.regularized_evolution as rea

    def unexpected(*args, **kwargs):
        pytest.fail("legacy/default path unexpectedly wrapped the evaluator")

    monkeypatch.setattr(rs, "class_budget_adapter", unexpected)
    monkeypatch.setattr(rea, "class_budget_adapter", unexpected)
    spec = factory()
    cfg = dict(seed=7, mu=8, max_unique=35, max_proposals=500, cache_enabled=cache)
    def run():
        ev, rng = EncodingEvaluator(spec, cache), make_rngs(7)
        result = runner(cfg, ev, rng, ListLogger(), spec=spec)
        states = [getattr(rng, s).bit_generator.state for s in ("init", "variation", "selection", "repair")]
        return result, ev.calls, states
    a, b = run(), run()
    assert a == b
    assert a[0]["stopped_by"] == ("max_unique" if cache else "max_calls")
    assert "archive" not in a[0]


@pytest.mark.parametrize("runner", [run_random_search, run_regularized_evolution])
def test_explicit_class_budget_matches_pre_wrapped_runner(runner):
    spec = nb201_spec()
    cfg = dict(seed=3, mu=8, max_unique=50, max_proposals=1000, budget_unit="canonical_class")
    def run(prewrap):
        base = EncodingEvaluator(spec)
        ev = class_budget_adapter(base, cfg, spec=spec) if prewrap else base
        rng = make_rngs(3)
        result = runner(cfg, ev, rng, ListLogger(), spec=spec)
        return result, base.calls, [getattr(rng, s).bit_generator.state for s in
                                   ("init", "variation", "selection", "repair")]
    assert run(False) == run(True)
