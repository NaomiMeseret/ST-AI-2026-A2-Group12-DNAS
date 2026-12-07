"""Tests for architecture-level diversity metrics in search logs."""
import unittest
from unittest.mock import patch

import numpy as np

from src.representation import to_index
from src.search import _population_diversity


class PopulationDiversityTests(unittest.TestCase):
    def test_known_pairwise_and_nearest_neighbor_hamming_distances(self):
        encodings = [
            (0, 0, 0, 0, 0, 0),
            (1, 0, 0, 0, 0, 0),
            (1, 1, 0, 0, 0, 0),
        ]
        indices = np.array([to_index(encoding) for encoding in encodings])

        metrics = _population_diversity(indices)

        self.assertAlmostEqual(metrics["mean_pairwise_hamming"], 2 / 9)
        self.assertAlmostEqual(metrics["mean_nearest_neighbor_hamming"], 1 / 6)

    def test_duplicate_indices_do_not_add_duplicate_pairs(self):
        encodings = [
            (0, 0, 0, 0, 0, 0),
            (1, 0, 0, 0, 0, 0),
            (1, 1, 0, 0, 0, 0),
        ]
        indices = np.array([to_index(encoding) for encoding in encodings])

        with_duplicate = _population_diversity(np.append(indices, indices[0]))
        without_duplicate = _population_diversity(indices)

        self.assertEqual(with_duplicate, without_duplicate)

    def test_operation_entropy_is_zero_for_constant_positions(self):
        encodings = [(2, 1, 3, 4, 0, 2)] * 4
        indices = np.array([to_index(encoding) for encoding in encodings])

        metrics = _population_diversity(indices)

        self.assertEqual(metrics["operation_entropy"], [0.0] * 6)

    def test_uniform_five_code_position_has_normalized_entropy_one(self):
        encodings = [(code, 2, 2, 2, 2, 2) for code in range(5)]
        indices = np.array([to_index(encoding) for encoding in encodings])

        metrics = _population_diversity(indices)

        self.assertAlmostEqual(metrics["operation_entropy"][0], 1.0)
        self.assertEqual(metrics["operation_entropy"][1:], [0.0] * 5)

    def test_hamming_uses_all_six_operation_positions(self):
        encodings = [
            (0, 0, 0, 0, 0, 0),
            (1, 1, 1, 0, 0, 0),
        ]
        metrics = _population_diversity(
            np.array([to_index(encoding) for encoding in encodings])
        )

        self.assertAlmostEqual(metrics["mean_pairwise_hamming"], 0.5)
        self.assertAlmostEqual(metrics["mean_nearest_neighbor_hamming"], 0.5)

    def test_single_unique_architecture_has_zero_hamming_metrics(self):
        index = to_index((4, 3, 2, 1, 0, 4))

        metrics = _population_diversity(np.array([index, index]))

        self.assertEqual(metrics["mean_pairwise_hamming"], 0.0)
        self.assertEqual(metrics["mean_nearest_neighbor_hamming"], 0.0)

    def test_metrics_do_not_mutate_indices_or_use_randomness(self):
        indices = np.array([
            to_index((0, 0, 0, 0, 0, 0)),
            to_index((4, 3, 2, 1, 0, 4)),
        ])
        original = indices.copy()

        with patch("numpy.random.default_rng", side_effect=AssertionError("RNG call")), \
             patch("numpy.random.choice", side_effect=AssertionError("RNG call")), \
             patch("numpy.random.random", side_effect=AssertionError("RNG call")):
            _population_diversity(indices)

        np.testing.assert_array_equal(indices, original)


if __name__ == "__main__":
    unittest.main()
