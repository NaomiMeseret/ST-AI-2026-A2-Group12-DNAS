import numpy as np
import pytest

from src.benchmarks.evoxbench import crossover, initial_population, is_valid, mutate, random_architecture, repair


def rng(seed=0):
    return np.random.default_rng(seed)


def test_initial_population_is_distinct_valid_and_reproducible():
    first, second = initial_population(rng(1), 40), initial_population(rng(1), 40)
    assert first.shape == (40, 5) and np.array_equal(first, second)
    assert all(is_valid(row) for row in first)
    assert len({tuple(row) for row in first}) == 40
    with pytest.raises(ValueError):
        initial_population(rng(), 32769)


def test_mutation_enabled_off_draws_nothing_and_pm_one_changes_each_gene():
    parent = (0, 1, 2, 3, 4)
    g = rng(3)
    state = g.bit_generator.state
    assert mutate(parent, g, enabled=False) is parent
    assert g.bit_generator.state == state
    child = mutate(parent, rng(4), pm=1.0)
    assert is_valid(child) and all(a != b for a, b in zip(parent, child))


def test_mutation_zero_probability_and_validation():
    parent = (0, 1, 2, 3, 4)
    assert mutate(parent, rng(), pm=0) == parent
    with pytest.raises(ValueError):
        mutate(parent, rng(), pm=1.1)
    with pytest.raises(ValueError):
        mutate((0, 1, 2, 3, 8), rng())


def test_crossover_zero_probability_draws_exactly_one_and_never_swaps():
    p1, p2 = (0, 0, 0, 0, 0), (7, 7, 7, 7, 7)
    actual_rng, reference_rng = rng(8), rng(8)
    reference_rng.random()
    assert crossover(p1, p2, actual_rng, pc=0) == (p1, p2)
    assert actual_rng.random() == reference_rng.random()


def test_crossover_probability_one_really_swaps_and_children_stay_valid():
    p1, p2 = (0, 0, 0, 0, 0), (7, 7, 7, 7, 7)
    c1, c2 = crossover(p1, p2, rng(0), pc=1)
    assert is_valid(c1) and is_valid(c2)
    assert any(a != b for a, b in zip(c1, p1)), "crossover must swap at least one gene for this seed"
    for i in range(5):
        assert {c1[i], c2[i]} == {p1[i], p2[i]}


def test_repair_clips_rounds_and_returns_none_for_unreadable_input():
    assert repair((0, 1, 2, 3, 4), rng()) == (0, 1, 2, 3, 4)
    repaired = repair((-2, 2.7, 4, 6, 99), rng())
    assert repaired == (0, 3, 4, 6, 7) and is_valid(repaired)
    assert repair((0, 1, 2, 3), rng()) is None
    assert repair((0, 1, 2, 3, np.nan), rng()) is None
