"""Unit tests for NSGA-II binary tournament parent selection."""
import random
import unittest
from unittest.mock import patch

import numpy as np

from src.selection import tournament_select
from src.selection.crowding_distance import crowding_distance
from src.selection.non_dominated_sort import fast_non_dominated_sort


def _reference_select(rank, crowd, n, rng):
    """Replay the specified sampling and winner rules with a reference RNG."""
    winners = []
    for _ in range(n):
        pair = rng.choice(len(rank), size=2, replace=False)
        first, second = map(int, pair)
        if rank[first] < rank[second]:
            winner = first
        elif rank[second] < rank[first]:
            winner = second
        elif crowd[first] > crowd[second]:
            winner = first
        elif crowd[second] > crowd[first]:
            winner = second
        else:
            winner = int(pair[rng.integers(2)])
        winners.append(winner)
    return np.asarray(winners, dtype=np.int64)


class TournamentSelectTests(unittest.TestCase):
    def test_lower_rank_wins_even_when_its_crowding_is_lower(self):
        rank = np.array([0, 1])
        crowd = np.array([0.0, np.inf])

        result = tournament_select(rank, crowd, 8, np.random.default_rng(0))

        np.testing.assert_array_equal(result, np.zeros(8, dtype=np.int64))

    def test_higher_crowding_wins_when_ranks_are_equal(self):
        rank = np.array([0, 0])
        crowd = np.array([1.0, 2.0])

        result = tournament_select(rank, crowd, 8, np.random.default_rng(1))

        np.testing.assert_array_equal(result, np.ones(8, dtype=np.int64))

    def test_complete_ties_can_select_either_candidate_for_same_ordered_pair(self):
        rank = np.array([0, 0])
        crowd = np.array([3.0, 3.0])
        outcomes_by_pair = {}

        for seed in range(100):
            reference_rng = np.random.default_rng(seed)
            pair = reference_rng.choice(2, size=2, replace=False)
            expected_winner = int(pair[reference_rng.integers(2)])
            actual = tournament_select(rank, crowd, 1, np.random.default_rng(seed))
            ordered_pair = tuple(int(index) for index in pair)
            outcomes_by_pair.setdefault(ordered_pair, set()).add(int(actual[0]))
            self.assertEqual(int(actual[0]), expected_winner)

        self.assertIn({0, 1}, outcomes_by_pair.values())

    def test_complete_ties_are_reproducible_for_equal_seeds(self):
        rank = np.zeros(4, dtype=np.int64)
        crowd = np.ones(4, dtype=np.float64)

        first = tournament_select(rank, crowd, 40, np.random.default_rng(3))
        second = tournament_select(rank, crowd, 40, np.random.default_rng(3))

        np.testing.assert_array_equal(first, second)

    def test_exact_rng_call_sequence_for_determined_and_complete_ties(self):
        cases = (
            (np.array([0, 1, 2]), np.array([1.0, 1.0, 1.0])),
            (np.array([0, 0, 1, 1]), np.array([5.0, 5.0, 7.0, 7.0])),
        )
        for rank, crowd in cases:
            with self.subTest(rank=rank.tolist()):
                actual_rng = np.random.default_rng(2026)
                expected_rng = np.random.default_rng(2026)
                expected = _reference_select(rank, crowd, 100, expected_rng)

                actual = tournament_select(rank, crowd, 100, actual_rng)

                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual_rng.bit_generator.state, expected_rng.bit_generator.state)

    def test_each_tournament_samples_distinct_candidates_but_winners_can_repeat(self):
        rank = np.array([0, 1])
        crowd = np.array([0.0, 0.0])

        result = tournament_select(rank, crowd, 5, np.random.default_rng(5))

        np.testing.assert_array_equal(result, np.zeros(5, dtype=np.int64))
        self.assertGreater(len(result), len(np.unique(result)))

    def test_returns_exactly_n_valid_indices_with_int64_dtype(self):
        rank = np.array([0, 0, 1, 1])
        crowd = np.array([np.inf, 1.0, 2.0, np.inf])

        result = tournament_select(rank, crowd, np.int64(25), np.random.default_rng(8))

        self.assertEqual(result.shape, (25,))
        self.assertEqual(result.dtype, np.dtype(np.int64))
        self.assertTrue(np.all((0 <= result) & (result < len(rank))))

    def test_population_with_fewer_than_two_candidates_is_invalid_even_for_zero_n(self):
        with self.assertRaises(ValueError):
            tournament_select(np.array([0]), np.array([0.0]), 2, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            tournament_select(np.array([], dtype=np.int64), np.array([]), 0, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            tournament_select(np.array([0]), np.array([0.0]), 0, np.random.default_rng(0))

    def test_zero_requested_parents_returns_empty_without_random_calls(self):
        rng = np.random.default_rng(14)
        before = rng.bit_generator.state

        result = tournament_select(np.array([0, 1]), np.array([1.0, 2.0]), 0, rng)

        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.dtype, np.dtype(np.int64))
        self.assertEqual(rng.bit_generator.state, before)

    def test_rank_and_crowd_must_be_one_dimensional_and_equal_length(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            tournament_select(np.zeros((2, 1)), np.zeros(2), 1, rng)
        with self.assertRaises(ValueError):
            tournament_select(np.zeros(2), np.zeros((2, 1)), 1, rng)
        with self.assertRaises(ValueError):
            tournament_select(np.zeros(2), np.zeros(3), 1, rng)

    def test_invalid_parent_counts_raise_value_error(self):
        rank = np.array([0, 0])
        crowd = np.array([1.0, 1.0])
        for n in (-1, 1.5, "2", True, np.bool_(False)):
            with self.subTest(n=n):
                with self.assertRaises(ValueError):
                    tournament_select(rank, crowd, n, np.random.default_rng(0))

    def test_only_the_supplied_generator_is_used(self):
        rank = np.array([0, 0])
        crowd = np.array([1.0, 1.0])
        rng = np.random.default_rng(7)

        with (
            patch("numpy.random.choice", side_effect=AssertionError("global NumPy RNG used")),
            patch("numpy.random.randint", side_effect=AssertionError("global NumPy RNG used")),
            patch("numpy.random.default_rng", side_effect=AssertionError("new RNG created")),
            patch("random.choice", side_effect=AssertionError("Python random module used")),
            patch("random.randint", side_effect=AssertionError("Python random module used")),
        ):
            result = tournament_select(rank, crowd, 5, rng)

        self.assertEqual(len(result), 5)

    def test_hand_built_front_ranks_and_crowding_are_aligned_to_population_rows(self):
        objectives = np.array(
            [[1.0, 5.0], [1.0, 5.0], [2.0, 4.0], [3.0, 3.0],
             [4.0, 2.0], [5.0, 1.0], [2.0, 6.0]],
            dtype=np.float64,
        )
        fronts = fast_non_dominated_sort(objectives)
        rank = np.empty(len(objectives), dtype=np.int64)
        crowd = np.empty(len(objectives), dtype=np.float64)
        for front_number, front in enumerate(fronts):
            rank[front] = front_number
            crowd[front] = crowding_distance(objectives, front)

        self.assertEqual(rank.tolist(), [0, 0, 0, 0, 0, 0, 1])
        self.assertTrue(np.isinf(crowd[0]) and np.isinf(crowd[1]))
        self.assertTrue(np.isinf(crowd[5]))
        self.assertTrue(np.all(np.isfinite(crowd[[2, 3, 4, 6]])))

        actual_rng = np.random.default_rng(77)
        expected_rng = np.random.default_rng(77)
        expected = _reference_select(rank, crowd, 100, expected_rng)
        actual = tournament_select(rank, crowd, 100, actual_rng)

        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual_rng.bit_generator.state, expected_rng.bit_generator.state)


if __name__ == "__main__":
    unittest.main()
