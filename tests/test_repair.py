"""Unit tests for src/representation/repair.py."""
import itertools

import numpy as np
import pytest

from src.representation import (
    is_connected, is_valid, repair, repair_connectivity, repair_range,
)

EDGES = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
ALL = list(itertools.product(range(5), repeat=6))


def reachable_by_graph_search(x):
    """Independent check: depth-first search over the non-zero edges."""
    adj = {n: [] for n in range(4)}
    for (a, b), code in zip(EDGES, x):
        if code != 0:
            adj[a].append(b)
    seen, stack = set(), [0]
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(adj[node])
    return 3 in seen


def test_is_connected_matches_graph_search_on_all_encodings():
    assert all(is_connected(x) == reachable_by_graph_search(x) for x in ALL)


def test_number_of_disconnected_encodings_is_341():
    assert sum(not is_connected(x) for x in ALL) == 341


def test_is_connected_rejects_invalid_input():
    with pytest.raises(ValueError):
        is_connected((0, 1, 2))


def test_connected_cell_is_unchanged_and_draws_no_random_numbers():
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    x = (0, 0, 0, 1, 0, 0)                      # direct edge 0->3
    assert repair_connectivity(x, rng) == x
    assert rng.bit_generator.state == state


def test_every_disconnected_cell_is_repaired_with_one_zero_edge_changed():
    rng = np.random.default_rng(1)
    for x in ALL:
        if is_connected(x):
            continue
        y = repair_connectivity(x, rng)
        assert is_valid(y) and is_connected(y)
        changed = [k for k in range(6) if x[k] != y[k]]
        assert len(changed) == 1
        k = changed[0]
        assert x[k] == 0 and 1 <= y[k] <= 4


def test_all_zero_cell_can_only_be_fixed_through_the_direct_edge():
    rng = np.random.default_rng(2)
    for _ in range(200):
        y = repair_connectivity((0,) * 6, rng)
        assert y[3] != 0 and sum(v != 0 for v in y) == 1


def test_repair_choices_are_spread_over_positions_and_codes():
    rng = np.random.default_rng(3)
    x = (1, 0, 0, 0, 0, 0)                      # fixable through x4 or x5
    results = [repair_connectivity(x, rng) for _ in range(4000)]
    positions = [next(k for k in range(6) if r[k] != x[k]) for r in results]
    assert set(positions) == {3, 4}
    assert abs(np.mean(np.array(positions) == 3) - 0.5) < 0.05
    codes = [r[p] for r, p in zip(results, positions)]
    assert set(codes) == {1, 2, 3, 4}


def test_repair_is_reproducible_for_a_seed():
    x = (0, 0, 0, 0, 0, 0)
    a = [repair_connectivity(x, np.random.default_rng(9)) for _ in range(3)]
    b = [repair_connectivity(x, np.random.default_rng(9)) for _ in range(3)]
    assert a == b


def test_repair_connectivity_checks_rng_type_only_when_it_needs_it():
    assert repair_connectivity((0, 0, 0, 1, 0, 0), None) == (0, 0, 0, 1, 0, 0)
    with pytest.raises(TypeError):
        repair_connectivity((0,) * 6, "seed")


@pytest.mark.parametrize("bad, expected", [
    ((9, 1, 1, 1, 1, 1), (4, 1, 1, 1, 1, 1)),
    ((-3, 1, 1, 1, 1, 1), (0, 1, 1, 1, 1, 1)),
    ((2.6, 1, 1, 1, 1, 1), (3, 1, 1, 1, 1, 1)),
    ([1, 2, 3, 4, 5, 6], (1, 2, 3, 4, 4, 4)),
    (np.array([7, 1, 1, 1, 1, 1], dtype=np.int64), (4, 1, 1, 1, 1, 1)),
    ((1, 2, 3, 4, 0, 1), (1, 2, 3, 4, 0, 1)),
])
def test_repair_range_clips_into_the_valid_range(bad, expected):
    out = repair_range(bad)
    assert out == expected and is_valid(out)
    assert all(type(v) is int for v in out)


@pytest.mark.parametrize("bad", [
    (1, 2, 3, 4, 0), (1, 2, 3, 4, 0, 1, 2), (float("nan"), 1, 1, 1, 1, 1),
    (float("inf"), 1, 1, 1, 1, 1), (True, 1, 1, 1, 1, 1), "012340", None, 7,
    {"a": 1}, np.zeros((2, 3), dtype=int), ("a", 1, 1, 1, 1, 1),
])
def test_repair_range_returns_none_when_not_repairable(bad):
    assert repair_range(bad) is None


def test_repair_pipeline():
    rng = np.random.default_rng(4)
    assert repair((9, 0, 0, 0, 0, 0), rng) is not None
    out = repair((9, 0, 0, 0, 0, 0), rng)
    assert is_valid(out) and is_connected(out)
    assert repair((1, 2), rng) is None
    # connectivity step can be switched off
    assert repair((0,) * 6, rng, connectivity=False) == (0,) * 6
