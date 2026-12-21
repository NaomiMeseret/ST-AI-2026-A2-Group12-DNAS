"""Opt-in real NAS-Bench-201 verification with a separate JSON report."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from importlib import metadata
import os
from pathlib import Path
import time
import unittest

from nas_201_api import NASBench201API

from src.benchmark.evaluator import DATASETS, DEFAULT_BENCHMARK_PATH, Evaluator
from src.representation import to_index

REPORT_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "processed"
    / "evaluator_check"
    / "real_evaluator_check.json"
)
ARCHITECTURE = (3, 2, 1, 3, 4, 3)


def _api_version() -> str | None:
    try:
        return metadata.version("nas-bench-201")
    except metadata.PackageNotFoundError:
        return None


def _write_report(report: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT_PATH.with_name(REPORT_PATH.name + ".part")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT_PATH)


class EvaluatorIntegrationTests(unittest.TestCase):
    def test_real_benchmark_lookup_for_all_datasets_and_write_report(self) -> None:
        if os.environ.get("RUN_NAS201_INTEGRATION") != "1":
            self.skipTest("set RUN_NAS201_INTEGRATION=1 to enable real benchmark lookup")

        started = time.monotonic()
        report = {
            "status": "failed",
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark_path": str(DEFAULT_BENCHMARK_PATH),
            "benchmark_size_bytes": None,
            "api_package": "nas-bench-201",
            "api_version": _api_version(),
            "architecture": {
                "encoding": list(ARCHITECTURE),
                "project_index": to_index(ARCHITECTURE),
            },
            "settings": {
                "datasets": list(DATASETS),
                "hp": "12",
                "validation_metric": "x-valid",
                "is_random": False,
                "cache_enabled": True,
            },
            "dataset_results": [],
            "test_accuracy_used": False,
        }

        try:
            path = DEFAULT_BENCHMARK_PATH
            if not path.is_file():
                raise FileNotFoundError(f"NAS-Bench-201 file not found: {path}")
            partial_suffixes = (".part", ".crdownload", ".tmp")
            partial_files = [
                path.with_name(path.name + suffix)
                for suffix in partial_suffixes
                if path.with_name(path.name + suffix).exists()
            ]
            if partial_files:
                raise RuntimeError(f"partial benchmark companion file(s) present: {partial_files}")
            report["benchmark_size_bytes"] = path.stat().st_size

            # Load the large benchmark once and share the real API across the
            # three fixed-dataset evaluator instances.
            api = NASBench201API(str(path), verbose=False)
            for dataset in DATASETS:
                evaluator = Evaluator(api=api, dataset=dataset, cache_enabled=True)
                objectives = evaluator.evaluate(ARCHITECTURE)
                accuracy = (1.0 - objectives[0]) * 100.0
                trials = evaluator.n_trials(ARCHITECTURE)
                self.assertGreaterEqual(accuracy, 0.0)
                self.assertLessEqual(accuracy, 100.0)
                self.assertGreater(objectives[1], 0.0)
                self.assertGreaterEqual(trials, 1)
                self.assertEqual(evaluator.n_calls(), 1)
                self.assertEqual(evaluator.n_unique(), 1)

                repeated = evaluator.evaluate(ARCHITECTURE)
                self.assertEqual(repeated, objectives)
                self.assertEqual(evaluator.n_calls(), 1)
                self.assertEqual(evaluator.n_unique(), 1)
                report["dataset_results"].append({
                    "dataset": dataset,
                    "validation_accuracy_percent": accuracy,
                    "validation_error": objectives[0],
                    "flops": objectives[1],
                    "n_trials": trials,
                    "first_evaluation_n_calls": 1,
                    "first_evaluation_n_unique": 1,
                    "repeat_evaluation_matches": repeated == objectives,
                    "repeat_evaluation_n_calls": evaluator.n_calls(),
                    "repeat_evaluation_n_unique": evaluator.n_unique(),
                })

            report["status"] = "passed"
        except Exception as exc:
            report["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            report["duration_seconds"] = time.monotonic() - started
            _write_report(report)


if __name__ == "__main__":
    unittest.main()
