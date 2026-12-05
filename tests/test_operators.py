import numpy as np
import pytest

from src.selection import (crowding_distance, environmental_selection,
                           fast_non_dominated_sort, rank_and_crowding,
                           tournament_select)

# hand-built example. rows: 0 (1,5) 1 (2,3) 2 (3,2) 3 (5,1) | 4 (2,5) 5 (3,3) 6 (5,2) | 7 (6,6)
F = np.array([[1, 5], [2, 3], [3, 2], [5, 1], [2, 5], [3, 3], [5, 2], [6, 6]], dtype=float)


def test_fronts_hand_example():
    fronts = fast_non_dominated_sort(F)
    assert [f.tolist() for f in fronts] == [[0, 1, 2, 3], [4, 5, 6], [7]]


def test_equal_vectors_do_not_dominate_each_other():
    fronts = fast_non_dominated_sort(np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]]))
    assert [f.tolist() for f in fronts] == [[0, 1], [2]]


def test_tie_in_one_objective():
    # (1,3) and (1,5): same f1, first dominates second
    fronts = fast_non_dominated_sort(np.array([[1.0, 5.0], [1.0, 3.0]]))
    assert [f.tolist() for f in fronts] == [[1], [0]]


def test_crowding_hand_example():
    cd = crowding_distance(F, np.array([0, 1, 2, 3]))
    # f1 range 4, f2 range 4. Row1: (3-1)/4 + (5-2)/4 = 1.25. Row2: (5-2)/4 + (3-1)/4 = 1.25
    assert np.isinf(cd[0]) and np.isinf(cd[3])
    assert cd[1] == pytest.approx(1.25) and cd[2] == pytest.approx(1.25)


def test_crowding_output_follows_front_order():
    cd = crowding_distance(F, np.array([3, 1, 0, 2]))
    assert np.isinf(cd[0]) and np.isinf(cd[2])
    assert cd[1] == pytest.approx(1.25) and cd[3] == pytest.approx(1.25)


def test_crowding_shared_boundary_value_all_inf_and_skipped_objective():
    Fb = np.array([[1.0, 4.0], [1.0, 2.0], [3.0, 1.0], [5.0, 0.5]])
    cd = crowding_distance(Fb, np.arange(4))
    assert np.isinf(cd[0]) and np.isinf(cd[1])        # both share f1 minimum 1.0
    assert np.isinf(cd[3]) and np.isinf(cd[0])        # f2 max is row 0, f2 min row 3
    Fc = np.array([[2.0, 1.0], [2.0, 2.0], [2.0, 3.0]])   # f1 constant: skipped
    cdc = crowding_distance(Fc, np.arange(3))
    assert np.isinf(cdc[0]) and np.isinf(cdc[2]) and cdc[1] == pytest.approx(1.0)


def test_environmental_selection_whole_fronts_then_truncate():
    assert environmental_selection(F, 4).tolist() == [0, 1, 2, 3]
    keep = environmental_selection(F, 6).tolist()
    assert keep[:4] == [0, 1, 2, 3] and len(keep) == 6
    # front 2 = rows 4,5,6 with F (2,5),(3,3),(5,2): rows 4 and 6 are boundaries (inf), row 5 is dropped
    assert keep == [0, 1, 2, 3, 4, 6]


def test_environmental_selection_zero_offspring_returns_parents():
    assert environmental_selection(F, 8).tolist() == list(range(8))
    assert environmental_selection(F[:5], 5).tolist() == list(range(5))


def test_elitism_nondominated_never_replaced_by_dominated():
    r = np.random.default_rng(0)
    for _ in range(50):
        G = r.random((80, 2))
        keep = environmental_selection(G, 40)
        front0 = fast_non_dominated_sort(G)[0]
        if len(front0) <= 40:
            assert set(front0) <= set(keep.tolist())
        assert len(set(keep.tolist())) == 40


def test_tournament_lower_rank_wins_and_tiebreaks():
    rank = np.array([0, 1])
    crowd = np.array([0.0, 99.0])
    r = np.random.default_rng(0)
    assert set(tournament_select(rank, crowd, 200, r).tolist()) == {0}
    rank2 = np.array([0, 0])
    assert set(tournament_select(rank2, np.array([1.0, 2.0]), 200, r).tolist()) == {1}
    # full tie, random: both appear about equally
    pick = tournament_select(rank2, np.array([np.inf, np.inf]), 4000, r)
    assert abs(np.mean(pick == 0) - 0.5) < 0.05


def test_tournament_two_distinct_and_pressure():
    rank = np.arange(10)
    crowd = np.zeros(10)
    r = np.random.default_rng(1)
    picks = tournament_select(rank, crowd, 20000, r)
    # best (rank 0) wins whenever drawn: P = 2/10 
    assert abs(np.mean(picks == 0) - 0.2) < 0.01
    assert np.mean(picks == 9) == 0.0     # worst never wins against a distinct rival


def test_tournament_reproducible_and_validates():
    rank, crowd = np.array([0, 0, 1, 1]), np.array([1.0, np.inf, 0.5, 0.5])
    a = tournament_select(rank, crowd, 50, np.random.default_rng(3))
    b = tournament_select(rank, crowd, 50, np.random.default_rng(3))
    assert a.tolist() == b.tolist()
    with pytest.raises(ValueError):
        tournament_select(np.array([0]), np.array([0.0]), 2, np.random.default_rng(0))


def test_rank_and_crowding_matches_fronts():
    rank, crowd = rank_and_crowding(F)
    assert rank.tolist() == [0, 0, 0, 0, 1, 1, 1, 2]
    assert np.isinf(crowd[0]) and np.isinf(crowd[3])
