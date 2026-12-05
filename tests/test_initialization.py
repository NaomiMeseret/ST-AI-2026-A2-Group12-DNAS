"""Tests for random streams and the initial population (owner of the code: Rahel). interfaces.md Section 6."""
import numpy as np

from tests.spec_helpers import require

is_valid = require("src.representation", "is_valid")
make_rngs, initial_population = require("src.representation", "make_rngs", "initial_population")


def test_initial_population_shape_and_validity():
    P = initial_population(make_rngs(1).init, 40)
    assert isinstance(P, np.ndarray)
    assert P.shape == (40, 6)
    assert P.dtype == np.int64
    assert all(is_valid(tuple(r)) for r in P)
    assert len({tuple(r) for r in P}) == 40          # 40 distinct encodings


def test_same_seed_gives_same_population():
    a = initial_population(make_rngs(7).init, 40)
    b = initial_population(make_rngs(7).init, 40)
    assert np.array_equal(a, b)


def test_different_seeds_give_different_populations():
    a = initial_population(make_rngs(1).init, 40)
    b = initial_population(make_rngs(2).init, 40)
    assert not np.array_equal(a, b)


def test_initial_population_uses_only_the_init_stream():
    """Using the variation or selection streams first must not change the
    initial population (this is what keeps main and mutation-off runs paired)."""
    clean = initial_population(make_rngs(11).init, 40)
    rngs = make_rngs(11)
    rngs.variation.random(1000)
    rngs.selection.random(1000)
    assert np.array_equal(clean, initial_population(rngs.init, 40))
