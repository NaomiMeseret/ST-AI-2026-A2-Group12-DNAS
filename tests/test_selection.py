"""Tests for src/selection. interfaces.md Section 4.

Hand-built example (columns: f1, f2; both minimized):
    row 0: (0.10, 0.80)  front 0
    row 1: (0.15, 0.50)  front 0
    row 2: (0.30, 0.20)  front 0
    row 3: (0.20, 0.60)  front 1  (dominated by row 1)
    row 4: (0.30, 0.70)  front 2  (dominated by rows 1 and 3)
Crowding in front 0: rows 0 and 2 are boundaries (+inf); row 1 gets
(0.30 - 0.10) / 0.20 + (0.80 - 0.20) / 0.60 = 1.0 + 1.0 = 2.0.
"""
import numpy as np

from tests.spec_helpers import require

fast_non_dominated_sort, crowding_distance, tournament_select, environmental_selection = require(
    "src.selection",
    "fast_non_dominated_sort", "crowding_distance", "tournament_select", "environmental_selection",
)

F = np.array([[0.10, 0.80], [0.15, 0.50], [0.30, 0.20], [0.20, 0.60], [0.30, 0.70]])


def as_sets(fronts):
    return [set(int(i) for i in f) for f in fronts]


# ---------- non-dominated sorting ----------

def test_sort_hand_example():
    assert as_sets(fast_non_dominated_sort(F)) == [{0, 1, 2}, {3}, {4}]


def test_sort_returns_arrays_of_row_indices():
    fronts = fast_non_dominated_sort(F)
    assert all(isinstance(f, np.ndarray) for f in fronts)
    assert sorted(int(i) for f in fronts for i in f) == [0, 1, 2, 3, 4]


def test_equal_vectors_do_not_dominate_each_other():
    G = np.array([[0.1, 0.5], [0.1, 0.5]])
    assert as_sets(fast_non_dominated_sort(G)) == [{0, 1}]


def test_tie_in_one_objective_is_dominance():
    G = np.array([[0.1, 0.5], [0.2, 0.5]])      # same f2, better f1
    assert as_sets(fast_non_dominated_sort(G)) == [{0}, {1}]


# ---------- crowding distance ----------

def test_crowding_hand_example():
    d = crowding_distance(F, np.array([0, 1, 2]))
    assert np.isinf(d[0]) and np.isinf(d[2])
    assert np.isclose(d[1], 2.0)


def test_crowding_keeps_input_order():
    d = crowding_distance(F, np.array([2, 1, 0]))
    assert np.isinf(d[0]) and np.isclose(d[1], 2.0) and np.isinf(d[2])


def test_crowding_skips_objective_with_no_range():
    G = np.array([[0.1, 0.5], [0.2, 0.5], [0.4, 0.5]])   # f2 identical
    d = crowding_distance(G, np.array([0, 1, 2]))
    assert np.isinf(d[0]) and np.isinf(d[2])
    assert np.isclose(d[1], 1.0)                         # (0.4 - 0.1) / 0.3, f2 adds 0
    assert np.all(np.isfinite(d[1:2]))


def test_crowding_shared_boundary_value():
    # rows 0 and 1 share the minimum f1 (0.1), so BOTH get +inf, even though
    # row 1 is not an extreme in f2. Row 3 is an extreme in f2.
    # Row 2: f1 neighbours 0.1 and 0.3 -> 0.2 / 0.2 = 1.0;
    #        f2 neighbours 0.1 and 0.4 -> 0.3 / 0.4 = 0.75; total 1.75
    G = np.array([[0.1, 0.5], [0.1, 0.4], [0.2, 0.3], [0.3, 0.1]])
    d = crowding_distance(G, np.array([0, 1, 2, 3]))
    assert np.isinf(d[0]) and np.isinf(d[1]) and np.isinf(d[3])
    assert np.isclose(d[2], 1.75)


# ---------- tournament selection ----------

def test_tournament_returns_n_valid_indices():
    rank = np.array([0, 0, 0, 1, 2])
    crowd = np.array([np.inf, 2.0, np.inf, np.inf, np.inf])
    out = tournament_select(rank, crowd, 40, np.random.default_rng(0))
    assert len(out) == 40
    assert all(0 <= int(i) < 5 for i in out)


def test_tournament_prefers_lower_rank():
    out = tournament_select(np.array([0, 1]), np.array([1.0, 1.0]), 4000, np.random.default_rng(1))
    assert np.mean(np.asarray(out) == 0) > 0.6


def test_tournament_prefers_larger_crowding_on_equal_rank():
    out = tournament_select(np.array([0, 0]), np.array([np.inf, 1.0]), 4000, np.random.default_rng(2))
    assert np.mean(np.asarray(out) == 0) > 0.6


def test_tournament_is_reproducible_with_same_rng_seed():
    rank, crowd = np.array([0, 0, 1, 1]), np.array([1.0, 1.0, 1.0, 1.0])
    a = tournament_select(rank, crowd, 50, np.random.default_rng(3))
    b = tournament_select(rank, crowd, 50, np.random.default_rng(3))
    assert np.array_equal(a, b)


# ---------- environmental selection ----------

def test_environmental_whole_fronts():
    assert set(int(i) for i in environmental_selection(F, 3)) == {0, 1, 2}
    assert set(int(i) for i in environmental_selection(F, 4)) == {0, 1, 2, 3}


def test_environmental_truncates_last_front_by_crowding():
    # mu = 2 cuts front 0; rows 0 and 2 (+inf) beat row 1 (2.0)
    assert set(int(i) for i in environmental_selection(F, 2)) == {0, 2}


def test_environmental_with_zero_offspring_returns_all_parents():
    rng = np.random.default_rng(4)
    parents = rng.random((40, 2))
    out = environmental_selection(parents, 40)
    assert sorted(int(i) for i in out) == list(range(40))
