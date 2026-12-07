"""Tests for the NSGA-II fast non-dominated sorting component."""
import unittest

import numpy as np

from src.selection.non_dominated_sort import fast_non_dominated_sort


class FastNonDominatedSortTests(unittest.TestCase):
    def assert_fronts(self, objectives: np.ndarray, expected: list[list[int]]) -> None:
        fronts = fast_non_dominated_sort(objectives)
        self.assertEqual([front.tolist() for front in fronts], expected)

    def test_empty_input_returns_no_fronts(self) -> None:
        self.assertEqual(fast_non_dominated_sort(np.empty((0, 2))), [])

    def test_array_like_input_is_accepted(self) -> None:
        self.assert_fronts([[0.1, 8.0], [0.2, 10.0]], [[0], [1]])

    def test_input_must_have_two_objectives(self) -> None:
        for objectives in (np.array([1.0, 2.0]), np.empty((3, 1)), np.empty((2, 3))):
            with self.subTest(shape=objectives.shape):
                with self.assertRaisesRegex(ValueError, r"shape \(N, 2\)"):
                    fast_non_dominated_sort(objectives)

    def test_non_finite_objectives_raise_value_error_and_identify_row(self) -> None:
        for value in (np.nan, np.inf, -np.inf):
            for column in (0, 1):
                objectives = np.array([[0.1, 8.0], [0.2, 10.0]])
                objectives[1, column] = value
                with self.subTest(value=value, column=column):
                    with self.assertRaisesRegex(ValueError, r"\[1\]"):
                        fast_non_dominated_sort(objectives)

    def test_single_candidate_forms_first_front(self) -> None:
        self.assert_fronts(np.array([[0.2, 10.0]]), [[0]])

    def test_identical_candidates_do_not_dominate_each_other(self) -> None:
        self.assert_fronts(np.array([[0.2, 10.0], [0.2, 10.0]]), [[0, 1]])

    def test_one_candidate_dominates_another(self) -> None:
        self.assert_fronts(np.array([[0.1, 8.0], [0.2, 10.0]]), [[0], [1]])

    def test_candidates_with_tradeoffs_are_in_same_front(self) -> None:
        self.assert_fronts(np.array([[0.1, 10.0], [0.2, 8.0]]), [[0, 1]])

    def test_multiple_fronts_are_returned_in_best_first_order(self) -> None:
        objectives = np.array([
            [0.1, 10.0],  # front 0: non-dominated tradeoff
            [0.2, 8.0],   # front 0
            [0.2, 11.0],  # front 1
            [0.3, 12.0],  # front 2
        ])
        self.assert_fronts(objectives, [[0, 1], [2], [3]])

    def test_every_original_row_index_appears_exactly_once(self) -> None:
        objectives = np.array([
            [0.1, 10.0],
            [0.2, 8.0],
            [0.2, 11.0],
            [0.3, 12.0],
            [0.2, 8.0],
        ])
        fronts = fast_non_dominated_sort(objectives)
        flattened = [int(index) for front in fronts for index in front]
        self.assertEqual(sorted(flattened), list(range(len(objectives))))

    def test_returns_original_row_indices_not_objective_values(self) -> None:
        objectives = np.array([[0.01, 900.0], [0.02, 1000.0], [0.03, 1100.0]])
        fronts = fast_non_dominated_sort(objectives)
        flattened = [int(index) for front in fronts for index in front]
        self.assertEqual(flattened, [0, 1, 2])
        self.assertTrue(all(np.issubdtype(front.dtype, np.integer) for front in fronts))


if __name__ == "__main__":
    unittest.main()
