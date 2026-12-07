"""Opt-in integration test against the real NAS-Bench-201 benchmark file."""
import os
import unittest

from src.benchmark.evaluator import DEFAULT_BENCHMARK_PATH, Evaluator


class EvaluatorIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        if os.environ.get("RUN_NAS201_INTEGRATION") != "1":
            self.skipTest("set RUN_NAS201_INTEGRATION=1 to enable real benchmark lookup")

        path = DEFAULT_BENCHMARK_PATH
        if not path.is_file():
            self.skipTest(f"benchmark file is not present: {path}")

        partial_suffixes = (".part", ".crdownload", ".tmp")
        partial_files = [
            path.with_name(path.name + suffix)
            for suffix in partial_suffixes
            if path.with_name(path.name + suffix).exists()
        ]
        if partial_files:
            self.skipTest(f"partial benchmark companion file(s) present: {partial_files}")

        self.evaluator = Evaluator(benchmark_path=path)

    def test_real_benchmark_lookup_returns_sane_values_and_uses_cache(self) -> None:
        arch = (3, 3, 3, 3, 3, 3)
        objectives = self.evaluator.evaluate(arch)
        accuracy_percent = (1.0 - objectives[0]) * 100.0

        self.assertGreaterEqual(accuracy_percent, 0.0)
        self.assertLessEqual(accuracy_percent, 100.0)
        self.assertGreater(objectives[1], 0.0)
        self.assertGreaterEqual(self.evaluator.n_trials(arch), 1)
        self.assertTrue(all(type(value) is float for value in objectives))

        self.assertEqual(self.evaluator.evaluate(arch), objectives)
        self.assertEqual(self.evaluator.n_unique(), 1)


if __name__ == "__main__":
    unittest.main()
