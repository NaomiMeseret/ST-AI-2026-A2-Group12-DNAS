"""Synthetic tests for exhaustive exact-front processing and resumption."""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from analysis import exact_front as exact
from src.benchmark.architecture import arch_to_benchmark_string
from src.representation import SPACE_SIZE, from_index, is_feasible, to_index


def record(index: int, f1: float, f2: float) -> dict:
    return {"index": index, "encoding": list(from_index(index)), "f1": f1, "f2": f2}


def tradeoff_records(n: int) -> dict[int, dict]:
    return {i: record(i, i / 10, float(n - i)) for i in range(n)}


class TableEvaluator:
    def __init__(self, values=None, *, fail_at=None):
        self.values = values or {}
        self.fail_at = fail_at
        self.calls = []

    def evaluate(self, architecture):
        index = to_index(architecture)
        self.calls.append(index)
        if index == self.fail_at:
            raise RuntimeError("synthetic interruption")
        return self.values.get(index, (index / 10, float(8 - index)))


class FakeInfo:
    def __init__(self, index, api):
        self.index, self.api = index, api

    def get_metrics(self, dataset, split, iepoch=None, is_random=False):
        self.api.metric_calls.append((dataset, split, iepoch, is_random))
        return {"accuracy": 100.0 - self.index}

    def get_compute_costs(self, dataset):
        self.api.cost_calls.append(dataset)
        return {"flops": float(8 - self.index)}

    def get_dataset_seeds(self, dataset):
        return [1, 2]


class FakeApi:
    def __init__(self, indices):
        self.arch_to_index = {
            arch_to_benchmark_string(from_index(i)): i for i in indices
        }
        self.meta_calls = []
        self.metric_calls = []
        self.cost_calls = []

    def query_index_by_arch(self, architecture_string):
        return self.arch_to_index[architecture_string]

    def query_meta_info_by_index(self, index, hp="12"):
        self.meta_calls.append((index, hp))
        return FakeInfo(index, self)


class ExactFrontTests(TestCase):
    def test_enumerates_all_15625_encodings_in_index_order(self):
        encodings = list(exact.enumerate_architectures())
        self.assertEqual(len(encodings), 15625)
        self.assertEqual(len({to_index(x) for x in encodings}), SPACE_SIZE)
        self.assertEqual(encodings[0], (0, 0, 0, 0, 0, 0))
        self.assertEqual(encodings[-1], (4, 4, 4, 4, 4, 4))

    def test_pareto_sweep_keeps_tied_objective_vectors_and_architecture_ids(self):
        rows = [
            record(0, 0.1, 0.9),
            record(1, 0.2, 0.8),
            record(2, 0.3, 0.95),  # dominated
            record(3, 0.2, 0.8),  # same objective vector, distinct architecture
            record(4, 0.9, 0.1),
            record(5, 0.1, 0.95),  # dominated at equal f1
        ]
        front = exact._pareto_front(rows)
        self.assertEqual([row["index"] for row in front], [0, 1, 3, 4])
        tied = [row for row in front if (row["f1"], row["f2"]) == (0.2, 0.8)]
        self.assertEqual([row["index"] for row in tied], [1, 3])
        self.assertNotEqual(tied[0]["encoding"], tied[1]["encoding"])

    def test_exact_front_artifact_flags_infeasible_front_architectures(self):
        evaluations = {i: record(i, 0.9, 1.1) for i in range(126)}
        # Five nondominated points; four are disconnected, and index 25 has
        # a direct 0->3 edge and is feasible.
        for i, objectives in enumerate(((0.1, 1.0), (0.2, 0.8), (0.3, 0.6), (0.4, 0.4))):
            evaluations[i] = record(i, *objectives)
        feasible_index = to_index((0, 0, 0, 1, 0, 0))
        self.assertEqual(feasible_index, 25)
        evaluations[feasible_index] = record(feasible_index, 0.5, 0.2)

        artifact = exact.build_dataset_artifact(
            "cifar100", evaluations, expected_n_encodings=126
        )
        self.assertEqual(artifact["exact_front_count"], 5)
        self.assertEqual(artifact["infeasible_front_count"], 4)
        self.assertFalse(artifact["exact_front"][0]["feasible"])
        self.assertTrue(artifact["exact_front"][-1]["feasible"])
        self.assertEqual(sum(not row["feasible"] for row in artifact["exact_front"]), 4)

    def test_normalization_bounds_use_all_evaluations(self):
        rows = [record(0, 0.2, 100.0), record(1, 0.7, 10.0), record(2, 0.4, 40.0), record(3, 0.9, 80.0)]
        bounds = exact._normalization_bounds(rows)
        self.assertEqual(bounds, {"f1_min": 0.2, "f1_max": 0.9, "f2_min": 10.0, "f2_max": 100.0})

    def test_nearest_rank_caps_use_distinct_flops_values(self):
        rows = [record(i, i / 10, f) for i, f in enumerate((1, 1, 2, 3, 4, 5, 6, 7, 8))]
        self.assertEqual(exact.calculate_flops_caps(rows), [2.0, 4.0, 6.0, 8.0])

    def test_cap_calculation_rejects_duplicate_or_insufficient_caps(self):
        with self.assertRaisesRegex(exact.ExactFrontError, "fewer than four distinct"):
            exact.calculate_flops_caps([record(i, i / 10, float(i % 3)) for i in range(6)])

    def test_tier_selection_breaks_ties_by_flops_then_architecture_index(self):
        rows = [
            record(8, 0.2, 2.0),
            record(4, 0.2, 1.0),
            record(3, 0.2, 1.0),
            record(2, 0.3, 0.5),
        ]
        selected = exact._select_reference_candidates(rows, [2.0])
        self.assertEqual(selected[0]["candidate"]["index"], 3)

    def test_cifar10_front_count_is_only_a_verification_warning(self):
        evaluations = tradeoff_records(8)
        with self.assertWarnsRegex(RuntimeWarning, "expected verification count is 27"):
            artifact = exact.build_dataset_artifact("cifar10-valid", evaluations, expected_n_encodings=8)
        self.assertEqual(artifact["exact_front_count"], 8)
        self.assertEqual(artifact["cifar10_expected_front_count_check"]["expected"], 27)
        self.assertFalse(artifact["cifar10_expected_front_count_check"]["matches"])

    def test_checkpoint_resumes_only_missing_architectures(self):
        with self.subTest("interruption and resume"):
            from tempfile import TemporaryDirectory

            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                first = TableEvaluator(fail_at=4)
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    exact.evaluate_dataset(
                        "cifar100", first, output_dir=root / "final",
                        intermediate_dir=root / "partial", benchmark_identity="synthetic",
                        checkpoint_interval=2, indices=range(8),
                    )
                checkpoint = json.loads((root / "partial/cifar100.json").read_text())
                self.assertEqual(len(checkpoint["evaluations"]), 4)
                self.assertEqual(set(checkpoint["metadata"]), {
                    "schema_version", "dataset", "n_encodings", "benchmark_identity",
                    "fidelity", "validation_split", "iepoch", "is_random",
                })

                resumed = TableEvaluator()
                artifact = exact.evaluate_dataset(
                    "cifar100", resumed, output_dir=root / "final",
                    intermediate_dir=root / "partial", benchmark_identity="synthetic",
                    checkpoint_interval=2, indices=range(8),
                )
                self.assertEqual(resumed.calls, [4, 5, 6, 7])
                self.assertEqual(artifact["n_encodings"], 8)
                self.assertTrue((root / "final/cifar100.json").is_file())
                already_complete = TableEvaluator()
                again = exact.evaluate_dataset(
                    "cifar100", already_complete, output_dir=root / "final",
                    intermediate_dir=root / "partial", benchmark_identity="synthetic",
                    checkpoint_interval=2, indices=range(8),
                )
                self.assertEqual(already_complete.calls, [])
                self.assertEqual(again, artifact)

    def test_checkpoint_rejects_corrupt_duplicate_incomplete_and_incompatible_records(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "cifar100.json"
            metadata = exact._expected_metadata("cifar100", "synthetic", 2)
            valid = record(0, 0.2, 2.0)

            path.write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(exact.ExactFrontError, "valid JSON"):
                exact._load_checkpoint(path, metadata, n_encodings=2)

            duplicate_rows = [valid, valid]
            path.write_text(json.dumps({
                "checkpoint_schema_version": exact.CHECKPOINT_SCHEMA_VERSION,
                "metadata": metadata,
                "evaluations": duplicate_rows,
                "integrity_sha256": exact._checkpoint_integrity(duplicate_rows),
            }), encoding="utf-8")
            with self.assertRaisesRegex(exact.ExactFrontError, "duplicate"):
                exact._load_checkpoint(path, metadata, n_encodings=2)

            incomplete = {"index": 0, "encoding": list(from_index(0)), "f1": 0.2}
            path.write_text(json.dumps({
                "checkpoint_schema_version": exact.CHECKPOINT_SCHEMA_VERSION,
                "metadata": metadata,
                "evaluations": [incomplete],
                "integrity_sha256": exact._checkpoint_integrity([incomplete]),
            }), encoding="utf-8")
            with self.assertRaisesRegex(exact.ExactFrontError, "fields"):
                exact._load_checkpoint(path, metadata, n_encodings=2)

            wrong_metadata = dict(metadata, dataset="ImageNet16-120")
            path.write_text(json.dumps({
                "checkpoint_schema_version": exact.CHECKPOINT_SCHEMA_VERSION,
                "metadata": wrong_metadata,
                "evaluations": [],
                "integrity_sha256": exact._checkpoint_integrity([]),
            }), encoding="utf-8")
            with self.assertRaisesRegex(exact.ExactFrontError, "incompatible"):
                exact._load_checkpoint(path, metadata, n_encodings=2)

            path.with_name(path.name + ".tmp").write_text("partial", encoding="utf-8")
            with self.assertRaisesRegex(exact.ExactFrontError, "interrupted checkpoint"):
                exact._load_checkpoint(path, metadata, n_encodings=2)

    def test_checkpoint_integrity_rejects_altered_valid_objectives(self):
        from tempfile import TemporaryDirectory

        for objective in ("f1", "f2"):
            with self.subTest(objective=objective), TemporaryDirectory() as tmp:
                path = Path(tmp) / "cifar100.json"
                metadata = exact._expected_metadata("cifar100", "synthetic", 2)
                exact._save_checkpoint(path, metadata, {
                    0: record(0, 0.2, 2.0),
                })
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["evaluations"][0][objective] += 0.01
                path.write_text(json.dumps(payload), encoding="utf-8")

                with self.assertRaisesRegex(exact.ExactFrontError, "integrity"):
                    exact._load_checkpoint(path, metadata, n_encodings=2)

    def test_failed_final_json_write_leaves_no_acceptable_partial_artifact(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir, intermediate_dir = root / "final", root / "partial"
            checkpoint = intermediate_dir / "cifar100.json"
            metadata = exact._expected_metadata("cifar100", "synthetic", 8)
            exact._save_checkpoint(checkpoint, metadata, tradeoff_records(8))
            final_path = output_dir / exact.OUTPUT_FILENAMES["cifar100"]

            real_dump = exact.json.dump
            write_count = 0

            def fail_final_json_write(payload, stream, **kwargs):
                nonlocal write_count
                write_count += 1
                if write_count == 2:  # checkpoint succeeds; final artifact serialization fails
                    raise OSError("synthetic JSON write failure")
                return real_dump(payload, stream, **kwargs)

            with patch.object(exact.json, "dump", side_effect=fail_final_json_write):
                with self.assertRaisesRegex(OSError, "JSON write failure"):
                    exact.evaluate_dataset(
                        "cifar100", TableEvaluator(), output_dir=output_dir,
                        intermediate_dir=intermediate_dir, benchmark_identity="synthetic",
                        indices=range(8),
                    )

            self.assertFalse(final_path.exists())
            self.assertFalse(final_path.with_name(final_path.name + ".tmp").exists())
            evaluator = TableEvaluator()
            artifact = exact.evaluate_dataset(
                "cifar100", evaluator, output_dir=output_dir,
                intermediate_dir=intermediate_dir, benchmark_identity="synthetic",
                indices=range(8),
            )
            self.assertTrue(final_path.is_file())
            self.assertEqual(evaluator.calls, [])
            self.assertEqual(json.loads(final_path.read_text()), artifact)

    def test_failed_final_replace_leaves_no_acceptable_partial_artifact(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir, intermediate_dir = root / "final", root / "partial"
            checkpoint = intermediate_dir / "cifar100.json"
            metadata = exact._expected_metadata("cifar100", "synthetic", 8)
            exact._save_checkpoint(checkpoint, metadata, tradeoff_records(8))
            final_path = output_dir / exact.OUTPUT_FILENAMES["cifar100"]

            real_replace = exact.os.replace
            replace_count = 0

            def fail_final_replace(source, destination):
                nonlocal replace_count
                replace_count += 1
                if replace_count == 2:  # checkpoint succeeds; final artifact replacement fails
                    raise OSError("synthetic replace failure")
                return real_replace(source, destination)

            with patch.object(exact.os, "replace", side_effect=fail_final_replace):
                with self.assertRaisesRegex(OSError, "replace failure"):
                    exact.evaluate_dataset(
                        "cifar100", TableEvaluator(), output_dir=output_dir,
                        intermediate_dir=intermediate_dir, benchmark_identity="synthetic",
                        indices=range(8),
                    )

            self.assertFalse(final_path.exists())
            self.assertFalse(final_path.with_name(final_path.name + ".tmp").exists())
            evaluator = TableEvaluator()
            artifact = exact.evaluate_dataset(
                "cifar100", evaluator, output_dir=output_dir,
                intermediate_dir=intermediate_dir, benchmark_identity="synthetic",
                indices=range(8),
            )
            self.assertTrue(final_path.is_file())
            self.assertEqual(evaluator.calls, [])
            self.assertEqual(json.loads(final_path.read_text()), artifact)

    def test_nearest_rank_caps_with_four_distinct_values(self):
        rows = [record(i, i / 10, float(value)) for i, value in enumerate((4, 1, 3, 2))]
        self.assertEqual(exact.calculate_flops_caps(rows), [1.0, 2.0, 3.0, 4.0])

    def test_nearest_rank_caps_when_distinct_count_is_not_divisible_by_four(self):
        rows = [record(i, i / 10, float(value)) for i, value in enumerate(range(1, 6))]
        self.assertEqual(exact.calculate_flops_caps(rows), [2.0, 3.0, 4.0, 5.0])

    def test_missing_indices_cannot_be_finalized(self):
        with self.assertRaisesRegex(exact.ExactFrontError, "coverage incomplete: missing=1"):
            exact.build_dataset_artifact("cifar100", {0: record(0, 0.2, 1.0)}, expected_n_encodings=2)

    def test_inconsistent_architecture_identity_is_rejected(self):
        bad = {"index": 0, "encoding": list(from_index(1)), "f1": 0.2, "f2": 1.0}
        with self.assertRaisesRegex(exact.ExactFrontError, "does not match"):
            exact._record_from_mapping(bad)

    def test_atomic_final_json_and_no_overwrite_of_invalid_existing_output(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifact.json"
            real_replace = exact.os.replace
            with patch.object(exact.os, "replace", wraps=real_replace) as replace:
                exact._atomic_json_write(path, {"complete": True})
            self.assertEqual(json.loads(path.read_text()), {"complete": True})
            replace.assert_called_once()
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

            final_dir, partial_dir = Path(tmp) / "final", Path(tmp) / "partial"
            final_dir.mkdir()
            final_path = final_dir / exact.OUTPUT_FILENAMES["cifar100"]
            final_path.write_text('{"incomplete": true}', encoding="utf-8")
            with self.assertRaisesRegex(exact.ExactFrontError, "incomplete"):
                exact.evaluate_dataset(
                    "cifar100", TableEvaluator(), output_dir=final_dir,
                    intermediate_dir=partial_dir, benchmark_identity="injected-evaluator",
                    indices=range(8),
                )
            self.assertEqual(final_path.read_text(), '{"incomplete": true}')

    def test_one_injected_api_is_reused_for_all_datasets_and_outputs_are_dataset_specific(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            api = FakeApi(range(8))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                results = exact.run_all_datasets(
                    api=api,
                    benchmark_identity="synthetic-api",
                    output_dir=Path(tmp) / "final",
                    intermediate_dir=Path(tmp) / "partial",
                    checkpoint_interval=2,
                    indices=range(8),
                )
            self.assertEqual(set(results), set(exact.DATASETS))
            self.assertEqual(len(api.meta_calls), 8 * 3)
            self.assertTrue(all(hp == "12" for _, hp in api.meta_calls))
            self.assertTrue(all(call[1:] == ("x-valid", None, False) for call in api.metric_calls))
            self.assertEqual(set(api.cost_calls), set(exact.DATASETS))
            for dataset, filename in exact.OUTPUT_FILENAMES.items():
                payload = json.loads((Path(tmp) / "final" / filename).read_text())
                self.assertEqual(payload["dataset"], dataset)
                self.assertEqual(payload["n_encodings"], 8)
                self.assertEqual(len(payload["normalization_bounds"]), 4)
                self.assertEqual(len(payload["flops_caps"]), 4)
                self.assertEqual(len(payload["exact_front_tier_reference_candidates"]), 4)

    def test_injected_evaluator_factory_does_not_initialize_real_api(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp, patch.object(
            exact, "_load_real_api", side_effect=AssertionError("real API must not load")
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                exact.run_all_datasets(
                    evaluator_factory=lambda _dataset: TableEvaluator(),
                    benchmark_identity="synthetic",
                    output_dir=Path(tmp) / "final",
                    intermediate_dir=Path(tmp) / "partial",
                    checkpoint_interval=8,
                    indices=range(8),
                )


if __name__ == "__main__":
    import unittest

    unittest.main()
