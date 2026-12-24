import numpy as np
import pytest

from src.benchmarks.nasbench301 import (
    InvalidArchitectureError, NB301Evaluator, SurrogateError, count_flops, initial_population,
    random_architecture,
)
from .fakes import FakeSurrogate


def arch(seed):
    return random_architecture(np.random.default_rng(seed))


def test_objectives_error_and_flops():
    ev = NB301Evaluator(FakeSurrogate(value=90.0))
    a = arch(0)
    f1, f2 = ev.evaluate(a)
    assert f1 == pytest.approx(0.10) and f2 == count_flops(a)
    assert 0 <= f1 <= 1


def test_evaluator_info_and_run_metadata_keep_common_objective_order():
    ev = NB301Evaluator(FakeSurrogate(value=90.0))
    a = arch(20)
    objective = ev.evaluate(a)
    assert objective == (pytest.approx(0.1), count_flops(a))
    details = ev.info(a)
    assert details["encoding"] == list(a)
    assert "normal=" in details["genotype"] and "reduce=" in details["genotype"]
    assert details["predicted_validation_accuracy"] == 90.0
    assert details["predicted_test_accuracy"] is None
    assert details["flops"] == count_flops(a)
    assert details["flops_config"]["layers"] == 8
    assert details["surrogate_name"] == "FakeSurrogate"
    meta = ev.run_metadata
    assert meta["objectives"] == ["validation_error", "flops_millions"]
    assert meta["objective_directions"] == ["min", "min"]
    assert meta["flops_convention"] == "1 MAC = 1 FLOP; objective unit is MFLOPs"


def test_info_exposes_optional_test_prediction_only_offline():
    class WithTestPrediction(FakeSurrogate):
        def __init__(self):
            super().__init__(value=92.0)
            self.test_calls = 0

        def predict_test(self, genotype):
            self.test_calls += 1
            return 91.0

    surrogate = WithTestPrediction()
    ev = NB301Evaluator(surrogate)
    a = arch(21)
    ev.evaluate(a)
    assert surrogate.test_calls == 0
    assert ev.info(a)["predicted_test_accuracy"] == 91.0
    assert surrogate.test_calls == 1


def test_info_requires_a_successfully_evaluated_architecture():
    ev = NB301Evaluator(FakeSurrogate())
    with pytest.raises(KeyError):
        ev.info(arch(22))


def test_cache_on_accounting():
    s = FakeSurrogate()
    ev = NB301Evaluator(s)
    a, b = arch(1), arch(2)
    r1 = ev.evaluate(a)
    assert ev.is_cached(a) and not ev.is_cached(b)
    assert ev.evaluate(a) == r1
    ev.evaluate(b)
    assert (ev.n_unique(), ev.n_calls(), ev.n_cache_hits(), s.calls) == (2, 2, 1, 2)
    assert ev.n_trials(a) == 1
    with pytest.raises(KeyError):
        ev.n_trials(arch(3))


def test_cache_off_every_call_is_a_query_but_unique_stays_distinct():
    s = FakeSurrogate()
    ev = NB301Evaluator(s, cache_enabled=False)
    a = arch(1)
    for _ in range(3):
        ev.evaluate(a)
    assert not ev.is_cached(a)
    assert (ev.n_unique(), ev.n_calls(), s.calls, ev.n_cache_hits()) == (1, 3, 3, 0)


def test_invalid_rejected_without_counting():
    s = FakeSurrogate()
    ev = NB301Evaluator(s)
    with pytest.raises(InvalidArchitectureError):
        ev.evaluate((0,) * 32)
    assert not ev.is_cached((0,) * 32) and not ev.is_cached(None)
    assert (ev.n_calls(), ev.n_unique(), s.calls) == (0, 0, 0)


def test_failed_surrogate_call_counts_as_call_not_unique():
    s = FakeSurrogate(fail_on=1)
    ev = NB301Evaluator(s)
    a = arch(4)
    with pytest.raises(RuntimeError):
        ev.evaluate(a)
    assert (ev.n_calls(), ev.n_unique()) == (1, 0) and not ev.is_cached(a)
    ev.evaluate(a)
    assert (ev.n_calls(), ev.n_unique()) == (2, 1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 100.5])
def test_unusable_surrogate_output_rejected(bad):
    ev = NB301Evaluator(FakeSurrogate(value=bad))
    with pytest.raises(SurrogateError):
        ev.evaluate(arch(5))
    assert ev.n_unique() == 0


def test_identity_is_the_tuple_and_equal_architectures_share_one_record():
    ev = NB301Evaluator(FakeSurrogate())
    a = arch(6)
    ev.evaluate(a)
    ev.evaluate(list(a))
    ev.evaluate(np.array(a))
    assert ev.n_unique() == 1 and ev.n_calls() == 1


def test_identity_unique_equals_distinct_tuples_over_a_stream():
    ev = NB301Evaluator(FakeSurrogate())
    rng = np.random.default_rng(0)
    stream = [arch(int(i)) for i in rng.integers(0, 30, size=200)]
    for a in stream:
        ev.evaluate(a)
    assert ev.n_unique() == len(set(stream)) == ev.n_calls()
    assert ev.n_calls() + ev.n_cache_hits() == len(stream)


def test_initial_population_distinct_and_evaluable():
    pop = initial_population(np.random.default_rng(0), 40)
    assert len({tuple(r) for r in pop}) == 40
    ev = NB301Evaluator(FakeSurrogate())
    for r in pop:
        ev.evaluate(r)
    assert ev.n_unique() == 40


def test_constructor_validation_and_flops_config():
    with pytest.raises(ValueError):
        NB301Evaluator(FakeSurrogate(), cache_enabled=1)
    from src.benchmarks.nasbench301 import FlopsConfig
    a = arch(7)
    small = NB301Evaluator(FakeSurrogate(), flops_config=FlopsConfig(init_channels=16))
    assert small.evaluate(a)[1] < NB301Evaluator(FakeSurrogate()).evaluate(a)[1]


def test_official_surrogate_missing_dir_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        NB301Evaluator(model_dir=tmp_path / "nope")
