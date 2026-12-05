"""Tests for src/operators (owner of the code: Rahel). interfaces.md Section 5."""
import numpy as np

from tests.spec_helpers import require

is_valid, from_index = require("src.representation", "is_valid", "from_index")
crossover, mutate = require("src.operators", "crossover", "mutate")

P1 = (0, 1, 2, 3, 4, 0)
P2 = (4, 3, 2, 1, 0, 4)


def test_crossover_outputs_are_valid_tuples():
    rng = np.random.default_rng(0)
    for i in range(2000):
        a, b = from_index(int(rng.integers(15625))), from_index(int(rng.integers(15625)))
        c1, c2 = crossover(a, b, rng)
        for c in (c1, c2):
            assert isinstance(c, tuple) and is_valid(c)


def test_crossover_with_pc_zero_copies_parents():
    rng = np.random.default_rng(1)
    for _ in range(200):
        c1, c2 = crossover(P1, P2, rng, pc=0.0)
        assert c1 == P1 and c2 == P2


def test_crossover_children_take_each_position_from_the_parents():
    rng = np.random.default_rng(2)
    for _ in range(500):
        c1, c2 = crossover(P1, P2, rng, pc=1.0)
        for i in range(6):
            assert sorted((c1[i], c2[i])) == sorted((P1[i], P2[i]))


def test_mutate_outputs_are_valid_tuples():
    rng = np.random.default_rng(3)
    for i in range(3000):
        x = from_index(int(rng.integers(15625)))
        y = mutate(x, rng)
        assert isinstance(y, tuple) and is_valid(y)


def test_mutate_pm_one_changes_every_position():
    rng = np.random.default_rng(4)
    for _ in range(500):
        y = mutate(P1, rng, pm=1.0)
        assert all(y[i] != P1[i] for i in range(6))   # new code is one of the other four


def test_mutate_pm_zero_changes_nothing():
    rng = np.random.default_rng(5)
    for _ in range(200):
        assert mutate(P1, rng, pm=0.0) == P1


def test_mutate_changes_one_position_on_average():
    rng = np.random.default_rng(6)
    changed = [sum(a != b for a, b in zip(P1, mutate(P1, rng))) for _ in range(20000)]
    assert abs(np.mean(changed) - 1.0) < 0.05


def test_mutation_off_returns_input_and_draws_no_random_numbers():
    rng = np.random.default_rng(7)
    untouched = np.random.default_rng(7)
    for _ in range(100):
        assert mutate(P1, rng, enabled=False) == P1
    # if mutate(enabled=False) had drawn numbers, the two streams would now differ
    assert rng.random() == untouched.random()
