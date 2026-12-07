"""Tests for NSGA-II environmental selection."""
import unittest
from unittest.mock import patch

import numpy as np

from src.selection import environmental_selection
from src.selection.crowding_distance import crowding_distance
from src.selection.environmental_selection import _normalized_hamming
from src.selection.non_dominated_sort import fast_non_dominated_sort


class EnvironmentalSelectionTests(unittest.TestCase):
    def test_disabled_mode_matches_the_existing_result_exactly(self) -> None:
        objectives = np.array([[0.0, 5.0], [1.0, 3.0], [2.0, 2.0], [4.0, 0.0]])
        architectures = np.arange(24, dtype=np.int64).reshape(4, 6) % 5

        expected = environmental_selection(objectives, 2)
        actual = environmental_selection(
            objectives, 2, X=architectures, genotype_aware=False
        )

        self.assertEqual(expected.tolist(), [0, 3])
        np.testing.assert_array_equal(actual, expected)

    def test_higher_crowding_distance_precedes_genotype_distance(self) -> None:
        objectives = np.array([[float(i), float(4 - i)] for i in range(4)])
        architectures = np.array([
            [4, 4, 4, 4, 4, 4],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2],
        ])
        front = np.arange(4, dtype=np.int64)

        with patch("src.selection.environmental_selection.fast_non_dominated_sort", return_value=[front]), \
             patch("src.selection.environmental_selection.crowding_distance", return_value=np.array([2., 1., 1., 1.])):
            result = environmental_selection(objectives, 1, X=architectures, genotype_aware=True)

        self.assertEqual(result.tolist(), [0])

    def test_normalized_hamming_distance_uses_six_operation_positions(self) -> None:
        self.assertEqual(
            _normalized_hamming(np.array([0, 0, 0, 0, 0, 0]), np.array([1, 0, 1, 0, 0, 0])),
            1 / 3,
        )

    def test_max_min_distance_is_recalculated_after_each_choice(self) -> None:
        objectives = np.array([[0., 0.], [1., 1.], [2., 2.], [3., 3.], [4., 4.]])
        architectures = np.array([
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 1],
        ])
        fronts = [np.array([0]), np.array([1, 2, 3, 4])]
        diagnostics = {}

        with patch("src.selection.environmental_selection.fast_non_dominated_sort", return_value=fronts), \
             patch("src.selection.environmental_selection.crowding_distance", return_value=np.ones(4)):
            result = environmental_selection(
                objectives, 3, X=architectures, genotype_aware=True,
                diagnostics=diagnostics,
            )

        # Row 1 is farthest from the already selected row 0. After selecting
        # it, row 3 has the largest minimum distance to rows 0 and 1.
        self.assertEqual(result.tolist(), [0, 1, 3])
        self.assertEqual(diagnostics["genotype_selection_changes"], 1)

    def test_first_choice_uses_mean_distance_within_the_crowding_tie(self) -> None:
        objectives = np.array([[0., 4.], [1., 3.], [2., 2.]])
        architectures = np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
            [4, 4, 4, 4, 4, 4],
        ])
        front = np.arange(3, dtype=np.int64)

        with patch("src.selection.environmental_selection.fast_non_dominated_sort", return_value=[front]), \
             patch("src.selection.environmental_selection.crowding_distance", return_value=np.ones(3)):
            result = environmental_selection(objectives, 1, X=architectures, genotype_aware=True)

        self.assertEqual(result.tolist(), [2])

    def test_equal_novelty_uses_lowest_original_row_index(self) -> None:
        objectives = np.array([[0., 3.], [1., 2.], [2., 1.]])
        architectures = np.zeros((3, 6), dtype=np.int64)
        front = np.arange(3, dtype=np.int64)

        with patch("src.selection.environmental_selection.fast_non_dominated_sort", return_value=[front]), \
             patch("src.selection.environmental_selection.crowding_distance", return_value=np.ones(3)):
            result = environmental_selection(objectives, 1, X=architectures, genotype_aware=True)

        self.assertEqual(result.tolist(), [0])

    def test_invalid_architecture_matrices_are_rejected(self) -> None:
        objectives = np.array([[0., 1.], [1., 0.]])
        invalid_matrices = (
            np.zeros((1, 6), dtype=np.int64),
            np.zeros((2, 5), dtype=np.int64),
            np.zeros((2, 6), dtype=float),
            np.zeros((2, 6), dtype=bool),
            np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 5]]),
        )
        for architectures in invalid_matrices:
            with self.subTest(shape=architectures.shape), self.assertRaises(ValueError):
                environmental_selection(objectives, 1, X=architectures, genotype_aware=True)
        with self.assertRaisesRegex(ValueError, "X is required"):
            environmental_selection(objectives, 1, genotype_aware=True)

    def test_genotype_mode_does_not_mutate_inputs_or_call_randomness(self) -> None:
        objectives = np.array([[0., 3.], [1., 2.], [2., 1.]])
        architectures = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2]])
        original_objectives = objectives.copy()
        original_architectures = architectures.copy()

        with patch("numpy.random.default_rng", side_effect=AssertionError("RNG call")), \
             patch("numpy.random.choice", side_effect=AssertionError("RNG call")), \
             patch("numpy.random.random", side_effect=AssertionError("RNG call")):
            environmental_selection(objectives, 1, X=architectures, genotype_aware=True)

        np.testing.assert_array_equal(objectives, original_objectives)
        np.testing.assert_array_equal(architectures, original_architectures)

    def test_accepts_complete_fronts_in_front_and_candidate_order(self) -> None:
        objectives = np.array([
            [0.0, 3.0],  # front 0
            [1.0, 2.0],  # front 0
            [1.0, 4.0],  # front 1
            [2.0, 5.0],  # front 2
        ])

        np.testing.assert_array_equal(environmental_selection(objectives, 3), [0, 1, 2])

    def test_selects_from_multiple_fronts_until_mu_is_reached(self) -> None:
        objectives = np.array([
            [0.0, 3.0],
            [1.0, 2.0],
            [1.0, 4.0],
            [2.0, 5.0],
            [3.0, 6.0],
        ])

        result = environmental_selection(objectives, 4)

        self.assertEqual(result.tolist(), [0, 1, 2, 3])
        self.assertEqual(len(result), 4)

    def test_truncated_front_prefers_larger_crowding_distance(self) -> None:
        objectives = np.array([[0.0, 5.0], [1.0, 3.0], [2.0, 2.0], [4.0, 0.0]])

        # Keep two candidates; the endpoints have infinite crowding distance.
        result = environmental_selection(objectives, 2)

        self.assertEqual(result.tolist(), [0, 3])

    def test_equal_distance_cutoff_prefers_lower_original_indices(self) -> None:
        objectives = np.array([[0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0]])
        front = np.array([3, 2, 1, 0], dtype=np.int64)
        equal_distances = np.array([1.0, 1.0, 1.0, 1.0])

        with patch("src.selection.environmental_selection.fast_non_dominated_sort", return_value=[front]), \
             patch("src.selection.environmental_selection.crowding_distance", return_value=equal_distances):
            result = environmental_selection(objectives, 2)

        self.assertEqual(result.tolist(), [0, 1])

    def test_cutoff_tie_uses_row_index_when_more_share_distance_than_slots(self) -> None:
        objectives = np.array([[float(i), float(10 - i)] for i in range(6)])
        front = np.array([5, 4, 3, 2, 1, 0], dtype=np.int64)
        distances = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0])

        with patch("src.selection.environmental_selection.fast_non_dominated_sort", return_value=[front]), \
             patch("src.selection.environmental_selection.crowding_distance", return_value=distances):
            result = environmental_selection(objectives, 3)

        self.assertEqual(result.tolist(), [5, 0, 1])

    def test_infinite_crowding_ties_are_broken_by_row_index(self) -> None:
        objectives = np.array([[float(i), float(10 - i)] for i in range(4)])
        front = np.array([3, 2, 1, 0], dtype=np.int64)
        distances = np.array([np.inf, np.inf, np.inf, np.inf])

        with patch("src.selection.environmental_selection.fast_non_dominated_sort", return_value=[front]), \
             patch("src.selection.environmental_selection.crowding_distance", return_value=distances):
            result = environmental_selection(objectives, 2)

        self.assertEqual(result.tolist(), [0, 1])

    def test_hand_built_example_integrates_sorting_crowding_and_selection(self) -> None:
        # Rows 0 and 1 share both the f1 minimum and f2 maximum. Rows 0-4
        # are non-dominated; rows 1 and 2 also tie on f1. Row 5 is dominated.
        objectives = np.array([
            [0.0, 5.0],
            [0.0, 5.0],
            [1.0, 4.0],
            [2.0, 3.0],
            [3.0, 1.0],
            [3.0, 2.0],
        ])
        fronts = fast_non_dominated_sort(objectives)
        self.assertEqual([front.tolist() for front in fronts], [[0, 1, 2, 3, 4], [5]])
        distances = crowding_distance(objectives, fronts[0])
        self.assertTrue(np.isinf(distances[0]))
        self.assertTrue(np.isinf(distances[1]))
        self.assertTrue(np.isinf(distances[4]))

        self.assertEqual(environmental_selection(objectives, 4).tolist(), [0, 1, 4, 3])

    def test_zero_offspring_returns_each_parent_once_as_int64(self) -> None:
        objectives = np.array([[0.0, 3.0], [1.0, 2.0], [2.0, 1.0]])

        result = environmental_selection(objectives, len(objectives))

        np.testing.assert_array_equal(result, np.arange(len(objectives)))
        self.assertEqual(result.dtype, np.dtype(np.int64))
        self.assertEqual(len(np.unique(result)), len(objectives))

    def test_output_contract_and_input_preservation(self) -> None:
        objectives = np.array([[0.0, 3.0], [1.0, 2.0], [1.0, 4.0], [2.0, 5.0]])
        original = objectives.copy()

        result = environmental_selection(objectives, 3)

        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.dtype, np.dtype(np.int64))
        self.assertEqual(len(result), 3)
        self.assertTrue(np.all((0 <= result) & (result < len(objectives))))
        self.assertEqual(len(np.unique(result)), len(result))
        np.testing.assert_array_equal(objectives, original)

    def test_makes_no_random_number_generator_calls(self) -> None:
        objectives = np.array([[0.0, 3.0], [1.0, 2.0], [1.0, 4.0]])

        with patch("numpy.random.default_rng", side_effect=AssertionError("RNG call")), \
             patch("numpy.random.choice", side_effect=AssertionError("RNG call")), \
             patch("numpy.random.random", side_effect=AssertionError("RNG call")):
            environmental_selection(objectives, 2)

    def test_invalid_shapes_raise_value_error(self) -> None:
        for objectives in (
            np.array([1.0, 2.0]),
            np.empty((3, 1)),
            np.empty((2, 3)),
        ):
            with self.subTest(shape=objectives.shape), self.assertRaises(ValueError):
                environmental_selection(objectives, 1)

    def test_non_finite_objectives_raise_value_error_in_either_column(self) -> None:
        for value in (np.nan, np.inf, -np.inf):
            for column in (0, 1):
                objectives = np.array([[0.0, 1.0], [1.0, 0.0]])
                objectives[1, column] = value
                with self.subTest(value=value, column=column):
                    with self.assertRaisesRegex(ValueError, r"\[1\]"):
                        environmental_selection(objectives, 1)

    def test_non_finite_objective_is_rejected_before_len_equals_mu_shortcut(self) -> None:
        objectives = np.array([[0.0, 1.0], [1.0, 0.0]])
        objectives[1, 0] = np.nan

        with self.assertRaisesRegex(ValueError, r"\[1\]"):
            environmental_selection(objectives, len(objectives))

    def test_empty_population_is_invalid_for_mu_zero_or_one(self) -> None:
        objectives = np.empty((0, 2))
        for mu in (0, 1):
            with self.subTest(mu=mu), self.assertRaises(ValueError):
                environmental_selection(objectives, mu)

    def test_empty_one_dimensional_objectives_fail_shape_validation(self) -> None:
        objectives = np.array([])
        for mu in (0, 1):
            with self.subTest(mu=mu), self.assertRaises(ValueError):
                environmental_selection(objectives, mu)

    def test_invalid_mu_values_raise_value_error(self) -> None:
        objectives = np.array([[0.0, 1.0], [1.0, 0.0]])
        for mu in (0, -1, 3, 1.5, True, np.bool_(False)):
            with self.subTest(mu=mu), self.assertRaises(ValueError):
                environmental_selection(objectives, mu)

    def test_numpy_integer_mu_is_accepted(self) -> None:
        objectives = np.array([[0.0, 1.0], [1.0, 0.0]])

        result = environmental_selection(objectives, np.int64(1))

        self.assertEqual(result.dtype, np.dtype(np.int64))
        self.assertEqual(len(result), 1)


if __name__ == "__main__":
    unittest.main()
