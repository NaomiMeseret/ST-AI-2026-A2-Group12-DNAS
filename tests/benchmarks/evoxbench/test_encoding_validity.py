import numpy as np
import pytest

from src.benchmarks.evoxbench import ARCH_CHOICES, SPACE_SIZE, decode, encode, from_index, is_valid, to_index
from src.benchmarks.evoxbench.validity import validity_errors


def test_encoding_round_trip_and_full_index_round_trip():
    assert SPACE_SIZE == 8 ** 5 == 32768
    for index in (0, 1, 127, 16384, SPACE_SIZE - 1):
        arch = from_index(index)
        assert is_valid(arch)
        assert to_index(arch) == index
        assert encode(decode(arch)) == arch
    assert decode((0, 1, 2, 3, 4)) == ARCH_CHOICES[:5]


@pytest.mark.parametrize("bad", [
    None, (0, 1, 2, 3), (0, 1, 2, 3, 4, 5), (False, 1, 2, 3, 4),
    (0.0, 1, 2, 3, 4), (0, 1, 2, 3, 8), (0, 1, 2, 3, np.nan),
    np.zeros((1, 5), dtype=int),
])
def test_validity_rejects_wrong_type_length_range_and_nonfinite(bad):
    assert not is_valid(bad)
    assert validity_errors(bad)


def test_validity_accepts_only_integer_choice_indices():
    assert is_valid((0, 7, 3, 1, 6))
    assert not is_valid((0, 7, 3, 1, 6.0))
    assert not is_valid((0, 7, 3, 1, True))


def test_encode_rejects_unknown_widths():
    with pytest.raises(ValueError):
        encode((8, 16, 24, 32, 72))
    with pytest.raises(ValueError):
        encode((8, 16, 24, 32, 64.0))
