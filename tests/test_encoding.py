"""Tests for src/representation (owner of the code: Rahel). interfaces.md Sections 1 and 6."""
import numpy as np
import pytest

from tests.spec_helpers import require

is_valid, to_index, from_index = require("src.representation", "is_valid", "to_index", "from_index")


# ---------- is_valid ----------

@pytest.mark.parametrize("x", [(0, 0, 0, 0, 0, 0), (4, 4, 4, 4, 4, 4), (0, 1, 2, 3, 4, 0)])
def test_is_valid_accepts_valid_architectures(x):
    assert is_valid(x) is True


@pytest.mark.parametrize("x", [
    (0, 1, 2, 3, 4),            # 5 elements
    (0, 1, 2, 3, 4, 0, 1),      # 7 elements
    (),                         # empty
    (0, 1, 2, 3, 4, 5),         # value above 4
    (0, 1, 2, 3, 4, -1),        # negative value
    (0, 1, 2.0, 3, 4, 0),       # float, even though 2.0 == 2
    (0, 1, True, 3, 4, 0),      # bool is a subclass of int but must be rejected
    (False, 1, 2, 3, 4, 0),
    ("0", 1, 2, 3, 4, 0),       # string element
    "012340",                   # a string of length 6
])
def test_is_valid_rejects_invalid_architectures(x):
    assert is_valid(x) is False


@pytest.mark.parametrize("x", [None, 5, object(), {"a": 1}, 3.5])
def test_is_valid_never_raises(x):
    assert is_valid(x) is False


def test_is_valid_accepts_numpy_integers():
    row = np.array([0, 1, 2, 3, 4, 0], dtype=np.int64)
    assert is_valid(tuple(row)) is True
    assert is_valid((np.int64(1),) * 6) is True


def test_is_valid_rejects_numpy_integer_out_of_range():
    assert is_valid((np.int64(5),) + (0,) * 5) is False


# ---------- to_index / from_index ----------

def test_index_formula_examples():
    assert to_index((0, 0, 0, 0, 0, 0)) == 0
    assert to_index((4, 4, 4, 4, 4, 4)) == 15624
    assert to_index((1, 0, 0, 0, 0, 0)) == 3125   # x1 is the most significant digit
    assert to_index((0, 0, 0, 0, 0, 1)) == 1


def test_index_round_trip_all_15625():
    seen = set()
    for i in range(15625):
        a = from_index(i)
        assert isinstance(a, tuple) and len(a) == 6
        assert is_valid(a)
        assert to_index(a) == i
        seen.add(a)
    assert len(seen) == 15625
