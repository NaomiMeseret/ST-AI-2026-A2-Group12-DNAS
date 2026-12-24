"""Opt-in checks against the official NAS-Bench-101 TFRecord."""
import os
from pathlib import Path
import unittest

import numpy as np

from src.benchmarks.nasbench101.encoding import encode
from src.benchmarks.nasbench101.evaluator import Evaluator101
from src.benchmarks.nasbench101.hashing import canonical_hash
from src.benchmarks.nasbench101.api import load_api


DATASET = Path("data/nasbench101/nasbench_only108.tfrecord")
RUN_REAL = (
    os.environ.get("RUN_NASBENCH101_INTEGRATION") == "1"
    and bool(os.environ.get("NASBENCH101_PYTHON"))
    and DATASET.is_file()
)


@unittest.skipUnless(
    RUN_REAL,
    "set RUN_NASBENCH101_INTEGRATION=1 and NASBENCH101_PYTHON with the dataset present",
)
class RealNASBench101Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api, model_spec = load_api(DATASET)
        cls.model_spec = staticmethod(model_spec)
        cls.evaluator = Evaluator101(api=cls.api, model_spec=model_spec)

    @classmethod
    def tearDownClass(cls):
        close = getattr(cls.api, "close", None)
        if close:
            close()

    def test_real_validation_repeats_objectives_cache_and_equivalence(self):
        streamed = list(self.api.iter_records(limit=2))
        self.assertEqual(len(streamed), 2)
        self.assertTrue(all(len(row["validation_repeats"]) == 3 for row in streamed))
        self.assertTrue(all(row["official_hash"] == row["api_hash"] for row in streamed))
        chain_1x1 = encode(
            [[0, 1, 0], [0, 0, 1], [0, 0, 0]],
            ["input", "conv1x1-bn-relu", "output"],
        )
        chain_3x3 = encode(
            [[0, 1, 0], [0, 0, 1], [0, 0, 0]],
            ["input", "conv3x3-bn-relu", "output"],
        )
        equivalent_with_isolated_vertex = encode(
            [[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
            ["input", "conv1x1-bn-relu", "maxpool3x3", "output"],
        )

        spec_a = self.model_spec(matrix=np.asarray(chain_1x1.matrix), ops=list(chain_1x1.ops))
        spec_b = self.model_spec(matrix=np.asarray(equivalent_with_isolated_vertex.matrix),
                                 ops=list(equivalent_with_isolated_vertex.ops))
        self.assertTrue(self.api.is_valid(spec_a))
        self.assertTrue(self.api.is_valid(spec_b))
        self.assertEqual(self.api.hash_spec(spec_a), self.api.hash_spec(spec_b))
        self.assertEqual(canonical_hash(chain_1x1), canonical_hash(equivalent_with_isolated_vertex))

        f1, f2 = self.evaluator.evaluate(chain_1x1)
        details = self.evaluator.metadata[canonical_hash(chain_1x1)]
        self.assertEqual(details["validation_accuracies"], [
            0.8270232081413269, 0.8224158883094788, 0.8240184187889099
        ])
        self.assertAlmostEqual(f1, 0.17551416158676147, places=12)
        self.assertEqual(f2, 611248128.0)
        self.assertEqual(details["n_trials"], 3)
        self.assertNotIn("test_accuracy", details)
        self.assertEqual(self.evaluator.evaluate(equivalent_with_isolated_vertex), (f1, f2))
        self.assertEqual(self.evaluator.n_unique(), 1)
        self.assertEqual(self.evaluator.n_calls(), 1)

        second = self.evaluator.evaluate(chain_3x3)
        second_details = self.evaluator.metadata[canonical_hash(chain_3x3)]
        self.assertAlmostEqual(second[0], 0.06336806217829383, places=12)
        self.assertEqual(second[1], 3027167232.0)
        self.assertEqual(second_details["n_trials"], 3)
        self.assertEqual(self.evaluator.n_unique(), 2)
        self.assertEqual(self.evaluator.n_calls(), 2)
        self.assertEqual(self.evaluator.environment["packages"]["tensorflow"], "2.21.0")
        self.assertEqual(self.evaluator.environment["packages"]["nasbench"], "1.0")


if __name__ == "__main__":
    unittest.main()
