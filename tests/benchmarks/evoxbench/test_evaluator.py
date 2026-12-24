import numpy as np
import pytest

from src.benchmarks.evoxbench import EvoXEvaluator
from tests.benchmarks.evoxbench.fakes import FakeC10MOP3


def arch(v=0):
    return (v, v, v, v, v)


def test_objective_order_and_parameter_exclusion():
    fake = FakeC10MOP3()
    evaluator = EvoXEvaluator(fake)
    objectives = evaluator.evaluate(arch(2))
    info = evaluator.info(arch(2))
    assert objectives == (0.12, 3480.0)
    assert tuple(info["raw_objectives"]) == ("prediction_error", "parameters", "flops")
    assert info["raw_objective_values"] == [0.12, 2040.0, 3480.0]
    assert len(objectives) == 2 and 2040.0 not in objectives
    assert all(type(value) is float for value in objectives)


def test_cache_on_counts_one_call_one_unique_and_three_trials():
    fake = FakeC10MOP3()
    evaluator = EvoXEvaluator(fake, cache_enabled=True)
    first = evaluator.evaluate(arch(1))
    assert evaluator.evaluate(list(arch(1))) == first
    assert evaluator.n_calls() == fake.calls == 1
    assert evaluator.n_unique() == 1
    assert evaluator.n_trials(arch(1)) == 3
    assert evaluator.is_cached(arch(1))


def test_cache_off_requeries_but_keeps_exact_tuple_identity():
    fake = FakeC10MOP3()
    evaluator = EvoXEvaluator(fake, cache_enabled=False)
    evaluator.evaluate(arch(1))
    evaluator.evaluate(arch(1))
    evaluator.evaluate(arch(2))
    assert evaluator.n_calls() == fake.calls == 3
    assert evaluator.n_unique() == 2
    assert not evaluator.is_cached(arch(1))


def test_failed_lookup_counts_call_but_not_unique():
    fake = FakeC10MOP3(fail_on_width=8)
    evaluator = EvoXEvaluator(fake, cache_enabled=True)
    with pytest.raises(RuntimeError):
        evaluator.evaluate(arch(0))
    assert evaluator.n_calls() == fake.calls == 1
    assert evaluator.n_unique() == 0


def test_invalid_input_fails_before_backend_call():
    fake = FakeC10MOP3()
    evaluator = EvoXEvaluator(fake)
    with pytest.raises(ValueError):
        evaluator.evaluate((False, 0, 0, 0, 0))
    assert fake.calls == evaluator.n_calls() == 0


def test_metadata_retains_raw_values_paths_and_task():
    evaluator = EvoXEvaluator(FakeC10MOP3(), database_path="db", data_path="data")
    evaluator.evaluate(arch(1))
    info = evaluator.info(arch(1))
    assert info["task"] == "C-10/MOP3"
    assert set(info["raw_objectives"]) == {"prediction_error", "parameters", "flops"}
    assert info["database_path"].endswith("db")
    assert info["data_path"].endswith("data")
    assert evaluator.run_metadata["objectives"] == ["validation_error", "flops"]


def test_batch_shape_and_finite_output_are_required():
    class Bad:
        def evaluate(self, X, true_eval=False):
            return np.asarray([[1.0, np.nan, 3.0]])
    evaluator = EvoXEvaluator(Bad())
    with pytest.raises(RuntimeError):
        evaluator.evaluate(arch(0))
    assert evaluator.n_calls() == 1 and evaluator.n_unique() == 0


def test_percentage_prediction_error_is_normalized_but_raw_value_is_retained():
    class PercentFake:
        def evaluate(self, X, true_eval=False):
            return np.asarray([[5.0, 123.0, 456.0]])
    evaluator = EvoXEvaluator(PercentFake(), cache_enabled=False)
    assert evaluator.evaluate(arch(0)) == (0.05, 456.0)
    assert evaluator.info(arch(0))["raw_objective_values"] == [5.0, 123.0, 456.0]


def test_flops_conversion_is_explicit_and_raw_value_is_retained():
    class RawFlopsFake:
        def evaluate(self, X, true_eval=False):
            return np.asarray([[0.12, 123_000_000.0, 456_000_000.0]])

    evaluator = EvoXEvaluator(RawFlopsFake(), flops_divisor=1_000_000.0)
    assert evaluator.evaluate(arch(0)) == (0.12, 456.0)
    info = evaluator.info(arch(0))
    assert info["raw_objective_values"] == [0.12, 123_000_000.0, 456_000_000.0]
    assert info["flops_divisor"] == 1_000_000.0
