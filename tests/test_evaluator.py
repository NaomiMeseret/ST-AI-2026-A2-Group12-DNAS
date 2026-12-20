"""Unit tests for the evaluator using an API-shaped fake."""
import unittest

import numpy as np

from src.benchmark import (
    BenchmarkLookupError,
    Evaluator,
    InvalidArchitectureError,
    arch_to_benchmark_string,
)


class FakeArchResults:
    """Test double matching ArchResults methods and return structures."""

    def __init__(self, accuracy: float = 91.5, flops: float = 123.5, seeds=None) -> None:
        self.accuracy = accuracy
        self.flops = flops
        self.seeds = list(seeds if seeds is not None else (777, 888, 999))
        self.metric_calls = []
        self.compute_cost_calls = []
        self.seed_calls = []

    def get_metrics(self, dataset, setname, iepoch=None, is_random=False):
        self.metric_calls.append((dataset, setname, iepoch, is_random))
        return {"accuracy": self.accuracy, "loss": 0.25}

    def get_compute_costs(self, dataset):
        self.compute_cost_calls.append(dataset)
        return {"flops": np.float64(self.flops), "params": np.float64(1.0)}

    def get_dataset_seeds(self, dataset):
        self.seed_calls.append(dataset)
        return list(self.seeds)


class FakeAPI:
    """Test double matching the inspected NASBench201API methods."""

    def __init__(self, infos=None) -> None:
        self.infos = infos or {
            (0, 1, 2, 3, 4, 0): FakeArchResults(),
            (1, 1, 1, 1, 1, 1): FakeArchResults(accuracy=80.0, flops=50.0),
        }
        self.index_by_string = {
            arch_to_benchmark_string(arch): index
            for index, arch in enumerate(self.infos)
        }
        self.query_calls = []
        self.meta_calls = []

    def query_index_by_arch(self, arch):
        self.query_calls.append(arch)
        return self.index_by_string.get(arch, -1)

    def query_meta_info_by_index(self, arch_index, hp: str = "12"):
        self.meta_calls.append((arch_index, hp))
        return list(self.infos.values())[arch_index]


class EvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.api = FakeAPI()
        self.evaluator = Evaluator(api=self.api)

    def test_evaluate_returns_correct_objectives_as_python_floats(self) -> None:
        result = self.evaluator.evaluate((0, 1, 2, 3, 4, 0))
        self.assertAlmostEqual(result[0], 0.085)
        self.assertEqual(result[1], 123.5)
        self.assertTrue(all(type(value) is float for value in result))

    def test_calls_api_with_agreed_architecture_dataset_fidelity_and_metric(self) -> None:
        arch = (0, 1, 2, 3, 4, 0)
        self.evaluator.evaluate(arch)
        info = self.api.infos[arch]
        self.assertEqual(self.api.query_calls, [arch_to_benchmark_string(arch)])
        self.assertEqual(self.api.meta_calls, [(0, "12")])
        self.assertEqual(info.metric_calls, [("cifar10-valid", "x-valid", None, False)])
        self.assertEqual(info.compute_cost_calls, ["cifar10-valid"])
        self.assertEqual(info.seed_calls, ["cifar10-valid"])

    def test_each_supported_dataset_is_used_for_metrics_flops_and_trials(self) -> None:
        arch = (0, 1, 2, 3, 4, 0)
        for dataset in ("cifar10-valid", "cifar100", "ImageNet16-120"):
            with self.subTest(dataset=dataset):
                api = FakeAPI()
                evaluator = Evaluator(api=api, dataset=dataset)
                evaluator.evaluate(arch)
                info = api.infos[arch]
                self.assertEqual(info.metric_calls, [(dataset, "x-valid", None, False)])
                self.assertEqual(info.compute_cost_calls, [dataset])
                self.assertEqual(info.seed_calls, [dataset])
                self.assertEqual(api.meta_calls, [(0, "12")])

    def test_unsupported_dataset_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Evaluator(api=self.api, dataset="cifar10")

    def test_dataset_is_fixed_for_evaluator_instance(self) -> None:
        evaluator = Evaluator(api=self.api, dataset="cifar100")
        with self.assertRaises(AttributeError):
            evaluator.dataset = "ImageNet16-120"

    def test_invalid_architecture_is_rejected_without_api_call(self) -> None:
        with self.assertRaises(InvalidArchitectureError):
            self.evaluator.evaluate((0, 1, 2, 3, 4, 5))
        self.assertFalse(self.api.query_calls)
        self.assertEqual(self.evaluator.n_unique(), 0)
        self.assertFalse(self.evaluator.is_cached((0, 1, 2, 3, 4, 5)))
        self.assertEqual(self.evaluator.n_calls(), 0)

    def test_numpy_integer_input_is_accepted(self) -> None:
        arch = np.array([0, 1, 2, 3, 4, 0], dtype=np.int64)
        result = self.evaluator.evaluate(arch)
        self.assertAlmostEqual(result[0], 0.085)
        self.assertEqual(result[1], 123.5)

    def test_equivalent_integer_inputs_share_one_cache_entry(self) -> None:
        python_arch = (0, 1, 2, 3, 4, 0)
        numpy_arch = tuple(np.int64(value) for value in python_arch)
        first = self.evaluator.evaluate(python_arch)
        second = self.evaluator.evaluate(numpy_arch)
        self.assertEqual(first, second)
        self.assertEqual(len(self.api.query_calls), 1)
        self.assertEqual(self.evaluator.n_unique(), 1)
        self.assertTrue(self.evaluator.is_cached(numpy_arch))

    def test_cache_hit_does_not_increase_unique_count(self) -> None:
        arch = (0, 1, 2, 3, 4, 0)
        self.evaluator.evaluate(arch)
        self.evaluator.evaluate(arch)
        self.assertEqual(self.evaluator.n_unique(), 1)
        self.assertEqual(len(self.api.query_calls), 1)
        self.assertEqual(self.evaluator.n_calls(), 1)

    def test_cache_off_repeats_lookup_but_counts_unique_architectures_once(self) -> None:
        arch = (0, 1, 2, 3, 4, 0)
        evaluator = Evaluator(api=self.api, cache_enabled=False)
        first = evaluator.evaluate(arch)
        self.assertEqual(evaluator.evaluate(arch), first)
        self.assertEqual(len(self.api.query_calls), 2)
        self.assertEqual(evaluator.n_calls(), 2)
        self.assertEqual(evaluator.n_unique(), 1)
        self.assertFalse(evaluator.is_cached(arch))
        self.assertEqual(evaluator.n_trials(arch), 3)

    def test_cache_on_counts_only_uncached_benchmark_lookups(self) -> None:
        self.evaluator.evaluate((0, 1, 2, 3, 4, 0))
        self.evaluator.evaluate((0, 1, 2, 3, 4, 0))
        self.evaluator.evaluate((1, 1, 1, 1, 1, 1))
        self.assertEqual(self.evaluator.n_calls(), 2)
        self.assertEqual(self.evaluator.n_unique(), 2)

    def test_distinct_architectures_increase_unique_count(self) -> None:
        self.evaluator.evaluate((0, 1, 2, 3, 4, 0))
        self.evaluator.evaluate((1, 1, 1, 1, 1, 1))
        self.assertEqual(self.evaluator.n_unique(), 2)

    def test_evaluator_instances_have_independent_caches(self) -> None:
        first = Evaluator(api=self.api)
        second = Evaluator(api=self.api)
        arch = (0, 1, 2, 3, 4, 0)
        first.evaluate(arch)
        self.assertEqual(first.n_unique(), 1)
        self.assertEqual(second.n_unique(), 0)
        second.evaluate(arch)
        self.assertEqual(second.n_unique(), 1)
        self.assertEqual(len(self.api.query_calls), 2)

    def test_trial_count_matches_available_seeds(self) -> None:
        arch = (0, 1, 2, 3, 4, 0)
        self.evaluator.evaluate(arch)
        self.assertEqual(self.evaluator.n_trials(arch), 3)

    def test_trial_count_for_unevaluated_architecture_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.evaluator.n_trials((0, 1, 2, 3, 4, 0))

    def test_unknown_architecture_is_not_cached_or_counted(self) -> None:
        arch = (4, 4, 4, 4, 4, 4)
        for _ in range(2):
            with self.assertRaises(BenchmarkLookupError):
                self.evaluator.evaluate(arch)
        self.assertEqual(self.api.query_calls, [arch_to_benchmark_string(arch)] * 2)
        self.assertEqual(self.evaluator.n_unique(), 0)
        self.assertFalse(self.evaluator.is_cached(arch))
        self.assertEqual(self.evaluator.n_calls(), 2)


if __name__ == "__main__":
    unittest.main()
