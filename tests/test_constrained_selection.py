import unittest

import numpy as np

from src.selection.constrained_selection import (
    constrained_dominates,
    constrained_non_dominated_sort,
    constrained_rank_and_crowding,
    constrained_tournament_select,
    constrained_tournament_select_many,
    crowded_compare,
    crowding_distance_by_front,
)
from src.selection.non_dominated_sort import fast_non_dominated_sort
from src.selection.parent_selection import tournament_select
from src.selection.ranking import rank_and_crowding


class ConstrainedDominanceTests(unittest.TestCase):
    def test_feasible_dominates_infeasible(self):
        self.assertTrue(constrained_dominates([10, 10], 0, [1, 1], 0.1))
        self.assertFalse(constrained_dominates([1, 1], 0.1, [10, 10], 0))

    def test_lower_positive_violation_dominates_higher(self):
        self.assertTrue(constrained_dominates([10, 10], 0.2, [1, 1], 0.3))
        self.assertFalse(constrained_dominates([1, 1], 0.3, [10, 10], 0.2))

    def test_equal_positive_violation_ignores_objectives(self):
        self.assertFalse(constrained_dominates([0, 0], 0.25, [1, 1], 0.25))
        self.assertFalse(constrained_dominates([1, 1], 0.25, [0, 0], 0.25))

    def test_feasible_candidates_use_pareto_dominance(self):
        self.assertTrue(constrained_dominates([1, 2], 0, [2, 3], 0))
        self.assertFalse(constrained_dominates([1, 3], 0, [2, 2], 0))

    def test_identical_vectors_and_one_objective_tie(self):
        self.assertFalse(constrained_dominates([1, 2], 0, [1, 2], 0))
        self.assertTrue(constrained_dominates([1, 2], 0, [1, 3], 0))
        self.assertFalse(constrained_dominates([1, 3], 0, [1, 2], 0))

    def test_validation(self):
        with self.assertRaises(ValueError):
            constrained_dominates([1, 2], 0, [1], 0)
        for violation in (-0.1, np.nan, np.inf):
            with self.subTest(violation=violation), self.assertRaises(ValueError):
                constrained_dominates([1], violation, [2], 0)
        for vector in ([1, np.nan], [np.inf], [], [[1, 2]]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                constrained_dominates(vector, 0, [1] * len(np.asarray(vector).reshape(-1)), 0)


class ConstrainedSortingTests(unittest.TestCase):
    def test_empty_population(self):
        fronts, ranks = constrained_non_dominated_sort(np.empty((0, 2)), [])
        self.assertEqual(fronts, [])
        self.assertEqual(ranks.dtype, np.int64)
        self.assertEqual(ranks.size, 0)

    def test_all_feasible_matches_ordinary_sorting(self):
        objectives = np.array([[1, 4], [2, 2], [4, 1], [3, 3], [2, 2]])
        fronts, ranks = constrained_non_dominated_sort(objectives, np.zeros(5))
        expected = fast_non_dominated_sort(objectives)
        self.assertEqual([front.tolist() for front in fronts], [front.tolist() for front in expected])
        for rank, front in enumerate(fronts):
            np.testing.assert_array_equal(ranks[front], rank)

    def test_all_infeasible_fronts_follow_violation_only(self):
        objectives = np.array([[9, 9], [0, 0], [1, 1], [0, 5]])
        fronts, ranks = constrained_non_dominated_sort(objectives, [0.4, 0.2, 0.2, 0.7])
        self.assertEqual([front.tolist() for front in fronts], [[1, 2], [0], [3]])
        np.testing.assert_array_equal(ranks, [1, 0, 0, 2])

    def test_mixed_feasible_and_infeasible_population(self):
        objectives = np.array([[0, 0], [9, 9], [1, 1], [2, 2]])
        fronts, ranks = constrained_non_dominated_sort(objectives, [0.1, 0, 0.1, 0.2])
        self.assertEqual([front.tolist() for front in fronts], [[1], [0, 2], [3]])
        np.testing.assert_array_equal(ranks, [1, 0, 1, 2])

    def test_equal_positive_violations_share_a_front(self):
        objectives = np.array([[0, 0], [10, 10], [1, 1]])
        fronts, ranks = constrained_non_dominated_sort(objectives, [0.3, 0.3, 0.4])
        self.assertEqual([front.tolist() for front in fronts], [[0, 1], [2]])
        np.testing.assert_array_equal(ranks, [0, 0, 1])

    def test_identical_vectors_and_objective_ties(self):
        objectives = np.array([[1, 3], [1, 3], [1, 4], [2, 2]])
        fronts, ranks = constrained_non_dominated_sort(objectives, [0, 0, 0, 0])
        self.assertEqual([front.tolist() for front in fronts], [[0, 1, 3], [2]])
        np.testing.assert_array_equal(ranks, [0, 0, 1, 0])

    def test_all_candidates_appear_once_with_matching_ranks(self):
        objectives = np.array([[1, 3], [2, 2], [3, 1], [3, 3], [4, 4]])
        fronts, ranks = constrained_non_dominated_sort(objectives, [0, 0.1, 0.1, 0.2, 0.3])
        members = [int(i) for front in fronts for i in front]
        self.assertEqual(sorted(members), list(range(len(objectives))))
        self.assertEqual(len(members), len(set(members)))
        for rank, front in enumerate(fronts):
            self.assertTrue(np.all(ranks[front] == rank))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            constrained_non_dominated_sort([[1, 2]], [])
        for objectives, violations in (
            (np.array([1, 2]), [0, 0]),
            (np.empty((2, 0)), [0, 0]),
            ([[1, np.nan]], [0]),
            ([[1, 2]], [np.inf]),
            ([[1, 2]], [-0.1]),
        ):
            with self.subTest(objectives=objectives, violations=violations), self.assertRaises(ValueError):
                constrained_non_dominated_sort(objectives, violations)


class CrowdingIntegrationTests(unittest.TestCase):
    def test_rank_and_crowding_are_aligned_with_population_rows(self):
        objectives = np.array([[1, 4], [2, 2], [4, 1], [3, 3]], dtype=float)
        ranks, crowding = constrained_rank_and_crowding(objectives, [0, 0, 0, 0])
        np.testing.assert_array_equal(ranks, [0, 0, 0, 1])
        self.assertEqual(ranks.dtype, np.int64)
        self.assertTrue(np.isinf(crowding[[0, 2]]).all())
        np.testing.assert_allclose(crowding[[1, 3]], [2.0, 0.0])
        self.assertTrue(np.issubdtype(crowding.dtype, np.floating))

    def test_all_feasible_rank_and_crowding_match_ordinary_ranking(self):
        objectives = np.array([[1, 4], [2, 2], [4, 1], [3, 3]], dtype=float)
        expected_ranks, expected_crowding = rank_and_crowding(objectives)
        ranks, crowding = constrained_rank_and_crowding(objectives, np.zeros(4))
        np.testing.assert_array_equal(ranks, expected_ranks)
        np.testing.assert_array_equal(crowding, expected_crowding)

    def test_empty_rank_and_crowding(self):
        ranks, crowding = constrained_rank_and_crowding(np.empty((0, 2)), [])
        self.assertEqual(ranks.dtype, np.int64)
        self.assertEqual(ranks.size, 0)
        self.assertEqual(crowding.size, 0)

    def test_rank_and_crowding_reject_invalid_inputs(self):
        for objectives, violations in (
            ([[1, 2]], []),
            ([[1, 2]], [0, 0]),
            ([[1, np.nan]], [0]),
            ([1, 2], [0]),
            (np.empty((0, 0)), []),
            ([[1, 2]], [-0.1]),
            ([[1, 2]], [np.inf]),
        ):
            with self.subTest(objectives=objectives, violations=violations), self.assertRaises(ValueError):
                constrained_rank_and_crowding(objectives, violations)

    def test_boundary_and_interior_distances(self):
        objectives = np.array([[0, 3], [1, 2], [2, 1], [3, 0]], dtype=float)
        distances = crowding_distance_by_front(objectives, [np.arange(4)])
        self.assertTrue(np.isinf(distances[[0, 3]]).all())
        np.testing.assert_allclose(distances[1:3], [4 / 3, 4 / 3])

    def test_crowding_is_calculated_separately_for_each_front(self):
        objectives = np.array([[0, 3], [1, 2], [2, 1], [4, 4], [5, 5]], dtype=float)
        distances = crowding_distance_by_front(objectives, [[0, 1, 2], [3, 4]])
        self.assertTrue(np.isinf(distances[:3][[0, 2]]).all())
        self.assertEqual(distances[1], 2.0)
        self.assertTrue(np.isinf(distances[3:]).all())

    def test_singleton_two_candidates_and_zero_range_objective(self):
        one = crowding_distance_by_front([[2, 4]], [[0]])
        np.testing.assert_array_equal(one, [0.0])
        two = crowding_distance_by_front([[0, 4], [1, 4]], [[0, 1]])
        self.assertTrue(np.isinf(two).all())
        three = crowding_distance_by_front([[0, 4], [1, 4], [2, 4]], [[0, 1, 2]])
        self.assertTrue(np.isinf(three[[0, 2]]).all())
        self.assertEqual(three[1], 1.0)
        self.assertFalse(np.isnan(three).any())

    def test_identical_points_have_zero_distance(self):
        distances = crowding_distance_by_front([[1, 2], [1, 2], [1, 2]], [[0, 1, 2]])
        np.testing.assert_array_equal(distances, [0.0, 0.0, 0.0])

    def test_feasibility_does_not_change_front_objective_crowding(self):
        objectives = np.array([[0, 3], [1, 2], [2, 1]])
        feasible, _ = constrained_non_dominated_sort(objectives, [0, 0, 0])
        infeasible, _ = constrained_non_dominated_sort(objectives, [0.1, 0.1, 0.1])
        np.testing.assert_array_equal(
            crowding_distance_by_front(objectives, feasible),
            crowding_distance_by_front(objectives, infeasible),
        )

    def test_fronts_must_cover_each_candidate_once(self):
        with self.assertRaises(ValueError):
            crowding_distance_by_front([[1, 2], [2, 1]], [[0]])
        with self.assertRaises(ValueError):
            crowding_distance_by_front([[1, 2], [2, 1]], [[0, 0], [1]])


class CrowdedComparisonAndTournamentTests(unittest.TestCase):
    def test_many_tournaments_return_int64_and_reproduce_seeded_manual_calls(self):
        ranks = np.array([0, 0, 1, 2], dtype=np.int64)
        crowding = np.array([1.0, 2.0, np.inf, 0.5])
        actual = constrained_tournament_select_many(
            ranks, crowding, 25, np.random.default_rng(44)
        )
        rng = np.random.default_rng(44)
        expected = np.empty(25, dtype=np.int64)
        for i in range(len(expected)):
            pair = rng.choice(len(ranks), size=2, replace=False)
            expected[i] = constrained_tournament_select(pair, ranks, crowding, rng)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.int64)

    def test_many_tournaments_allow_repeated_winners(self):
        selected = constrained_tournament_select_many(
            [0, 1], [1.0, 1.0], 12, np.random.default_rng(7)
        )
        self.assertEqual(selected.tolist(), [0] * 12)

    def test_many_tournament_rng_use_only_adds_tie_break_draws(self):
        ranks = [0, 1, 2]
        crowding = [1.0, 1.0, 1.0]
        actual_rng = np.random.default_rng(91)
        expected_rng = np.random.default_rng(91)
        constrained_tournament_select_many(ranks, crowding, 10, actual_rng)
        for _ in range(10):
            expected_rng.choice(len(ranks), size=2, replace=False)
        self.assertEqual(actual_rng.integers(1000), expected_rng.integers(1000))

        tied_rng = np.random.default_rng(92)
        expected_tied_rng = np.random.default_rng(92)
        constrained_tournament_select_many([0, 0], [1.0, 1.0], 1, tied_rng)
        expected_tied_rng.choice(2, size=2, replace=False)
        expected_tied_rng.integers(2)
        self.assertEqual(tied_rng.integers(1000), expected_tied_rng.integers(1000))

    def test_many_tournament_validates_inputs(self):
        valid_rng = np.random.default_rng(0)
        for ranks, crowding, n, rng in (
            ([0], [0.0], 0, valid_rng),
            ([0, 1], [0.0], 1, valid_rng),
            ([[0, 1]], [0.0], 1, valid_rng),
            ([0, -1], [0.0, 1.0], 1, valid_rng),
            ([0.0, 1.0], [0.0, 1.0], 1, valid_rng),
            ([0, 1], [0.0, np.nan], 1, valid_rng),
            ([0, 1], [-1.0, 0.0], 1, valid_rng),
            ([0, 1], [0.0, 1.0], -1, valid_rng),
            ([0, 1], [0.0, 1.0], 1.0, valid_rng),
            ([0, 1], [0.0, 1.0], True, valid_rng),
        ):
            with self.subTest(ranks=ranks, crowding=crowding, n=n), self.assertRaises(ValueError):
                constrained_tournament_select_many(ranks, crowding, n, rng)
        with self.assertRaises(TypeError):
            constrained_tournament_select_many([0, 1], [0, 1], 1, None)

    def test_comparison_order_and_ties(self):
        self.assertEqual(crowded_compare(0, 0.1, 1, np.inf), -1)
        self.assertEqual(crowded_compare(1, np.inf, 1, 2.0), -1)
        self.assertEqual(crowded_compare(1, np.inf, 1, np.inf), 0)
        self.assertEqual(crowded_compare(2, 1.0, 2, 2.0), 1)

    def test_rank_and_crowding_winners(self):
        self.assertEqual(
            constrained_tournament_select([0, 1], [0, 1], [0.0, np.inf], np.random.default_rng(1)), 0
        )
        self.assertEqual(
            constrained_tournament_select([0, 1], [0, 0], [1.0, 2.0], np.random.default_rng(1)), 1
        )

    def test_tie_break_uses_explicit_rng_only_on_tie(self):
        actual_rng = np.random.default_rng(15)
        expected_rng = np.random.default_rng(15)
        expected = [0, 1][int(expected_rng.integers(2))]
        actual = constrained_tournament_select([0, 1], [0, 0], [1.0, 1.0], actual_rng)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_rng.integers(100), expected_rng.integers(100))

        actual_rng = np.random.default_rng(9)
        expected_rng = np.random.default_rng(9)
        self.assertEqual(constrained_tournament_select([1, 0], [0, 1], [2, 1], actual_rng), 0)
        self.assertEqual(actual_rng.integers(100), expected_rng.integers(100))

    def test_same_candidate_wins_without_rng_consumption(self):
        actual_rng = np.random.default_rng(3)
        expected_rng = np.random.default_rng(3)
        self.assertEqual(constrained_tournament_select([1, 1], [0, 0], [1, 1], actual_rng), 1)
        self.assertEqual(actual_rng.integers(100), expected_rng.integers(100))

    def test_seeded_reproducibility(self):
        ranks = [0, 0, 0]
        crowd = [1.0, 1.0, 1.0]
        pairs = ([0, 1], [1, 2], [2, 0])
        rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
        a = [constrained_tournament_select(p, ranks, crowd, rng_a) for p in pairs]
        b = [constrained_tournament_select(p, ranks, crowd, rng_b) for p in pairs]
        self.assertEqual(a, b)

    def test_all_feasible_selection_matches_unconstrained_for_same_rng_stream(self):
        objectives = np.array([[1, 4], [2, 2], [4, 1], [3, 3]])
        fronts, ranks = constrained_non_dominated_sort(objectives, np.zeros(4))
        ordinary_fronts = fast_non_dominated_sort(objectives)
        np.testing.assert_array_equal(ranks, np.array([0, 0, 0, 1]))
        self.assertEqual([f.tolist() for f in fronts], [f.tolist() for f in ordinary_fronts])
        crowd = crowding_distance_by_front(objectives, fronts)
        actual = constrained_tournament_select  # explicit-pair API uses the same comparator as ordinary selection
        rng_a, rng_b = np.random.default_rng(77), np.random.default_rng(77)
        constrained_winners, ordinary_winners = [], []
        for _ in range(30):
            pair = rng_a.choice(len(ranks), size=2, replace=False)
            constrained_winners.append(actual(pair, ranks, crowd, rng_a))
            ordinary_winners.extend(tournament_select(ranks, crowd, 1, rng_b).tolist())
        self.assertEqual(constrained_winners, ordinary_winners)

    def test_invalid_tournament_inputs(self):
        with self.assertRaises(TypeError):
            constrained_tournament_select([0, 1], [0, 0], [1, 1], None)
        for pair in ([0], [0, 2], [-1, 0], [0.0, 1]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                constrained_tournament_select(pair, [0, 0], [1, 1], np.random.default_rng(0))
        with self.assertRaises(ValueError):
            constrained_tournament_select([0, 1], [0, 0], [1], np.random.default_rng(0))
        with self.assertRaises(ValueError):
            constrained_tournament_select([0, 1], [0, -1], [1, 1], np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
