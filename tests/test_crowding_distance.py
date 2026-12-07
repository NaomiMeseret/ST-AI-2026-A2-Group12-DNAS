"""Tests for NSGA-II crowding distance."""
import unittest

import numpy as np

from src.selection.crowding_distance import crowding_distance


class CrowdingDistanceTests(unittest.TestCase):
    def test_empty_front_returns_empty_array(self) -> None:
        result = crowding_distance(np.array([[0.1, 10.0]]), np.array([], dtype=int))
        self.assertEqual(result.shape, (0,))

    def test_non_finite_objectives_raise_value_error_in_either_column(self) -> None:
        for value in (np.nan, np.inf, -np.inf):
            for column in (0, 1):
                objectives = np.array([[0.1, 10.0], [0.2, 8.0]])
                objectives[1, column] = value
                with self.subTest(value=value, column=column):
                    with self.assertRaises(ValueError):
                        crowding_distance(objectives, np.array([0, 1]))

    def test_non_finite_objective_outside_front_is_rejected(self) -> None:
        objectives = np.array([[0.1, 10.0], [0.2, 8.0], [0.3, 6.0]])
        objectives[2, 1] = np.inf

        with self.assertRaises(ValueError):
            crowding_distance(objectives, np.array([0, 1]))

    def test_finite_objectives_still_allow_infinite_boundary_distances(self) -> None:
        objectives = np.array([[0.1, 10.0], [0.2, 8.0], [0.3, 6.0]])

        result = crowding_distance(objectives, np.array([0, 1, 2]))

        self.assertTrue(np.isinf(result[0]))
        self.assertAlmostEqual(result[1], 2.0)
        self.assertTrue(np.isinf(result[2]))

    def test_single_candidate_gets_zero_distance(self) -> None:
        result = crowding_distance(np.array([[0.1, 10.0]]), np.array([0]))
        np.testing.assert_array_equal(result, np.array([0.0]))

    def test_two_candidates_with_zero_range_objectives_get_zero_distance(self) -> None:
        objectives = np.array([[0.1, 10.0], [0.1, 10.0]])
        result = crowding_distance(objectives, np.array([0, 1]))
        np.testing.assert_array_equal(result, np.zeros(2))

    def test_two_candidates_with_nonzero_range_objective_get_infinite_distance(self) -> None:
        objectives = np.array([[0.1, 10.0], [0.2, 8.0]])
        result = crowding_distance(objectives, np.array([0, 1]))
        self.assertTrue(np.all(np.isinf(result)))

    def test_two_candidates_skip_zero_range_but_keep_nonzero_range_boundaries(self) -> None:
        objectives = np.array([[0.1, 10.0], [0.2, 10.0]])
        result = crowding_distance(objectives, np.array([0, 1]))
        self.assertTrue(np.all(np.isinf(result)))

    def test_six_candidate_example_in_supplied_front_order(self) -> None:
        objectives = np.array([
            [0.10, 100.0],
            [0.20, 60.0],
            [0.30, 30.0],
            [0.25, 80.0],
            [0.35, 90.0],
            [0.50, 20.0],
        ])
        # F, C, B, A: deliberately reverse the example's listed order.
        result = crowding_distance(objectives, np.array([5, 2, 1, 0]))
        self.assertTrue(np.isinf(result[0]))
        self.assertAlmostEqual(result[1], 1.25)
        self.assertAlmostEqual(result[2], 1.375)
        self.assertTrue(np.isinf(result[3]))

    def test_identical_objective_vectors_with_zero_range_contribute_zero(self) -> None:
        objectives = np.array([[0.2, 10.0], [0.2, 10.0], [0.2, 10.0]])
        result = crowding_distance(objectives, np.array([0, 1, 2]))
        np.testing.assert_array_equal(result, np.zeros(3))

    def test_zero_range_objective_is_skipped(self) -> None:
        objectives = np.array([[2.0, 5.0], [1.0, 5.0], [3.0, 5.0]])
        result = crowding_distance(objectives, np.array([0, 1, 2]))
        self.assertEqual(result[0], 1.0)
        self.assertTrue(np.isinf(result[1]))
        self.assertTrue(np.isinf(result[2]))

    def test_all_candidates_sharing_extreme_values_are_boundaries(self) -> None:
        objectives = np.array([
            [0.0, 5.0],
            [0.0, 5.0],
            [1.0, 5.0],
            [2.0, 5.0],
            [2.0, 5.0],
        ])
        result = crowding_distance(objectives, np.array([2, 4, 0, 3, 1]))
        self.assertEqual(result[0], 1.0)
        for output_position in (1, 2, 3, 4):
            self.assertTrue(np.isinf(result[output_position]))

    def test_ties_are_broken_by_original_row_index(self) -> None:
        objectives = np.array([
            [0.0, 7.0],
            [2.0, 7.0],
            [2.0, 7.0],
            [5.0, 7.0],
            [1.0, 7.0],
        ])
        # Row 1 precedes row 2 at the tied objective value. This makes their
        # neighbour gaps 1/5 and 3/5 respectively, despite front order [2, 1].
        result = crowding_distance(objectives, np.array([2, 4, 1, 3, 0]))
        self.assertAlmostEqual(result[0], 3.0 / 5.0)
        self.assertAlmostEqual(result[1], 2.0 / 5.0)
        self.assertAlmostEqual(result[2], 1.0 / 5.0)
        self.assertTrue(np.isinf(result[3]))
        self.assertTrue(np.isinf(result[4]))

    def test_duplicate_objective_vectors_are_supported_inside_a_varied_front(self) -> None:
        objectives = np.array([
            [0.0, 10.0],
            [1.0, 8.0],
            [1.0, 8.0],
            [2.0, 4.0],
            [3.0, 0.0],
        ])
        result = crowding_distance(objectives, np.array([0, 1, 2, 3, 4]))
        self.assertTrue(np.isinf(result[0]))
        self.assertTrue(np.isfinite(result[1]))
        self.assertTrue(np.isfinite(result[2]))
        self.assertTrue(np.isfinite(result[3]))
        self.assertTrue(np.isinf(result[4]))


if __name__ == "__main__":
    unittest.main()
