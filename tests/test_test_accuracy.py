"""Mocked tests for the separate post-search test-accuracy reader."""
from __future__ import annotations

import unittest

from analysis import test_accuracy as reader
from src.benchmark.architecture import arch_to_benchmark_string
from src.representation import to_index


class FakeInfo:
    def __init__(self, api, dataset, split):
        self.api, self.dataset, self.split = api, dataset, split

    def get_metrics(self, dataset, split, iepoch=None, is_random=False):
        self.api.metric_calls.append((dataset, split, iepoch, is_random))
        if self.api.missing_metrics:
            raise KeyError("test split unavailable")
        return {"accuracy": 61.25}

    def get_dataset_seeds(self, dataset):
        self.api.seed_queries.append(dataset)
        return [111, 777] if dataset == "cifar10" else [111]


class FakeApi:
    def __init__(self, *, missing_arch=False, missing_metrics=False):
        self.missing_arch = missing_arch
        self.missing_metrics = missing_metrics
        self.architecture_queries = []
        self.meta_queries = []
        self.metric_calls = []
        self.seed_queries = []

    def query_index_by_arch(self, architecture_string):
        self.architecture_queries.append(architecture_string)
        return -1 if self.missing_arch else 14958

    def query_meta_info_by_index(self, index, hp="12"):
        self.meta_queries.append((index, hp))
        return FakeInfo(self, None, None)


def candidate(dataset):
    encoding = (3, 2, 1, 3, 4, 3)
    return {
        "dataset": dataset,
        "method": "NSGA-II-Repair",
        "seed": 2,
        "tier": 1,
        "cap": 100.0,
        "architecture_index": to_index(encoding),
        "encoding": list(encoding),
        "validation_error": 0.2,
        "flops": 50.0,
    }


class TestAccuracyReaderTests(unittest.TestCase):
    def test_maps_all_datasets_to_the_correct_test_dataset_and_split(self):
        expected = {
            "cifar10-valid": ("cifar10", "ori-test"),
            "cifar100": ("cifar100", "x-test"),
            "ImageNet16-120": ("ImageNet16-120", "x-test"),
        }
        for protocol_dataset, (api_dataset, split) in expected.items():
            with self.subTest(dataset=protocol_dataset):
                api = FakeApi()
                result = reader.evaluate_candidates([candidate(protocol_dataset)], api)["results"][0]
                self.assertEqual(api.metric_calls, [(api_dataset, split, None, False)])
                self.assertEqual(api.seed_queries, [api_dataset])
                self.assertEqual(result["test_split"], split)
                self.assertEqual(result["fidelity"], "200")
                self.assertEqual(result["trial_count"], 2 if api_dataset == "cifar10" else 1)

    def test_queries_with_200_epoch_mean_and_returns_expected_fields(self):
        api = FakeApi()
        selected = candidate("cifar100")
        result = reader.evaluate_candidates([selected], api)["results"][0]
        self.assertEqual(api.meta_queries, [(14958, "200")])
        self.assertEqual(api.metric_calls, [("cifar100", "x-test", None, False)])
        self.assertEqual(api.architecture_queries, [arch_to_benchmark_string(selected["encoding"])])
        self.assertEqual(result["architecture_index"], selected["architecture_index"])
        self.assertEqual(result["benchmark_index"], 14958)
        self.assertEqual(result["test_accuracy"], 61.25)
        self.assertEqual(result["trial_count"], 1)
        self.assertEqual(result["status"], "evaluated")

    def test_project_architecture_index_is_not_used_as_api_index(self):
        api = FakeApi()
        selected = candidate("cifar100")
        self.assertNotEqual(selected["architecture_index"], 14958)
        reader.evaluate_candidates([selected], api)
        self.assertEqual(api.meta_queries[0][0], 14958)

    def test_missing_architecture_is_reported_without_fabricating_accuracy(self):
        api = FakeApi(missing_arch=True)
        result = reader.evaluate_candidates([candidate("cifar100")], api)["results"][0]
        self.assertEqual(result["status"], "unavailable_benchmark_record")
        self.assertIsNone(result["test_accuracy"])
        self.assertIn("not found", result["error"])
        self.assertEqual(api.meta_queries, [])

    def test_missing_test_metric_is_reported_without_fabricating_accuracy(self):
        api = FakeApi(missing_metrics=True)
        result = reader.evaluate_candidates([candidate("ImageNet16-120")], api)["results"][0]
        self.assertEqual(result["status"], "unavailable_benchmark_record")
        self.assertIsNone(result["test_accuracy"])
        self.assertIn("test split unavailable", result["error"])

    def test_explicit_empty_tier_candidate_is_preserved_without_lookup(self):
        api = FakeApi()
        no_candidate = {
            "dataset": "cifar100", "method": "REA", "seed": 4,
            "tier": 2, "cap": 30.0, "status": "no_candidate",
            "architecture_index": None, "encoding": None,
            "validation_error": None, "flops": None,
        }
        result = reader.evaluate_candidates([no_candidate], api)["results"][0]
        self.assertEqual(result["status"], "no_candidate")
        self.assertIsNone(result["test_accuracy"])
        self.assertEqual(api.architecture_queries, [])

    def test_invalid_or_misaligned_candidate_is_rejected(self):
        selected = candidate("cifar100")
        selected["architecture_index"] += 1
        selected["status"] = "selected"
        with self.assertRaisesRegex(reader.TestAccuracyError, "must match"):
            reader._validate_candidate(selected)


if __name__ == "__main__":
    unittest.main()
