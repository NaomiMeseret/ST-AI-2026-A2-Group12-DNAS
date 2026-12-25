import io
import json
import unittest

from experiments.qnehvi.benchmark_worker import serve


class TestBenchmarkWorker(unittest.TestCase):
    def test_protocol_evaluates_resets_and_reports_errors(self):
        class Evaluator:
            run_metadata = {"benchmark": "test"}

            def __init__(self):
                self._cache = {}
                self._evaluated = set()
                self._n_calls = 0

            def evaluate(self, x):
                self._n_calls += 1
                self._evaluated.add(tuple(x))
                return 0.2, 12.0

        evaluator = Evaluator()
        source = io.StringIO('\n'.join(json.dumps(r) for r in [
            {"action": "evaluate", "architecture": [1, 2]}, {"action": "reset"}, {"action": "bad"}
        ]))
        sink = io.StringIO()
        serve(evaluator, source, sink)
        replies = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual(replies[0]["metadata"], {"benchmark": "test"})
        self.assertEqual(replies[1]["objectives"], [0.2, 12.0])
        self.assertTrue(replies[2]["ok"])
        self.assertIn("error", replies[3])
        self.assertEqual(evaluator._n_calls, 0)
        self.assertFalse(evaluator._evaluated)


if __name__ == "__main__":
    unittest.main()
