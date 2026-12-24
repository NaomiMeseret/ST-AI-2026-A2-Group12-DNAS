import unittest

import numpy as np

from analysis.metrics import REF, hv_fraction
from analysis.nasbench101_exhaustive import (
    audit_identity_rows,
    normalization_bounds,
    objective_front_vectors,
    retain_front_architectures,
)
from src.benchmarks.nasbench101.encoding import encode
from src.benchmarks.nasbench101.hashing import canonical_form, canonical_hash


class ExhaustiveAnalysisTests(unittest.TestCase):
    def test_canonical_form_and_hash_preserve_equivalent_graph_identity(self):
        graph = encode([[0, 1, 0], [0, 0, 1], [0, 0, 0]],
                       ["input", "conv1x1-bn-relu", "output"])
        equivalent = encode(
            [[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
            ["input", "conv1x1-bn-relu", "maxpool3x3", "output"],
        )
        self.assertEqual(canonical_form(graph), canonical_form(equivalent))
        self.assertEqual(canonical_hash(graph), canonical_hash(equivalent))
        self.assertEqual(canonical_hash(graph),
                         "e9ac429880c4093d1917c7214c76cd4ef9092cc20f0db9f840da82ef0225adf5")

    def test_identity_audit_counts_exact_one_to_one_mapping(self):
        rows = [
            {"official_hash": "o1", "api_hash": "o1", "project_hash": "p1",
             "official_valid": True},
            {"official_hash": "o2", "api_hash": "o2", "project_hash": "p2",
             "official_valid": True},
        ]
        result = audit_identity_rows(rows)
        self.assertEqual(result["enumerated_records"], 2)
        self.assertEqual(result["unique_official_hashes"], 2)
        self.assertEqual(result["unique_project_hashes"], 2)
        self.assertEqual(result["matching_identities"], 2)
        self.assertEqual(result["mismatch_count"], 0)

    def test_identity_audit_detects_project_collision(self):
        rows = [
            {"official_hash": "o1", "api_hash": "o1", "project_hash": "p",
             "official_valid": True},
            {"official_hash": "o2", "api_hash": "o2", "project_hash": "p",
             "official_valid": True},
        ]
        result = audit_identity_rows(rows)
        self.assertEqual(result["unique_project_hashes"], 1)
        self.assertEqual(result["mismatch_count"], 1)
        self.assertIn("project_hash_collision_across_official_hashes",
                      result["mismatches"][0]["reasons"])

    def test_normalization_bounds_use_global_minimum_and_maximum(self):
        bounds = normalization_bounds([[0.1, 10], [0.3, 30], [0.2, 20]])
        self.assertEqual(bounds, {"f1_min": 0.1, "f1_max": 0.3,
                                  "f2_min": 10.0, "f2_max": 30.0})
        with self.assertRaises(ValueError):
            normalization_bounds([[1, 1], [1, 2]])

    def test_pareto_front_deduplicates_objective_vectors_and_keeps_tradeoffs(self):
        points = np.array([[0.1, 5], [0.1, 5], [0.2, 4], [0.3, 6], [0.4, 3]])
        np.testing.assert_array_equal(
            objective_front_vectors(points),
            np.array([[0.1, 5], [0.2, 4], [0.4, 3]]),
        )

    def test_all_architectures_with_tied_front_objectives_are_retained(self):
        rows = [
            {"official_hash": "a", "f1": 0.1, "f2": 5.0},
            {"official_hash": "b", "f1": 0.1, "f2": 5.0},
            {"official_hash": "c", "f1": 0.2, "f2": 6.0},
        ]
        front = objective_front_vectors([[r["f1"], r["f2"]] for r in rows])
        retained = retain_front_architectures(rows, front)
        self.assertEqual([row["official_hash"] for row in retained], ["a", "b"])

    def test_hypervolume_fraction_is_one_for_the_exact_reference_front(self):
        self.assertEqual(REF, (1.1, 1.1))
        exact = np.array([[0.0, 1.0], [1.0, 0.0]])
        bounds = {"f1_min": 0.0, "f1_max": 1.0,
                  "f2_min": 0.0, "f2_max": 1.0}
        self.assertAlmostEqual(hv_fraction(exact, exact, bounds), 1.0)


if __name__ == "__main__":
    unittest.main()
