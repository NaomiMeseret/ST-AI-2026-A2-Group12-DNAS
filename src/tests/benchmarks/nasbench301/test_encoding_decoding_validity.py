import numpy as np
import pytest

from src.benchmarks.nasbench301 import (
    GENES_PER_NODE, N_GENES, OPS, SPACE_SIZE, Genotype, as_arch, decode, encode, is_valid,
    random_architecture, validity_errors,
)

RNG = lambda s=0: np.random.default_rng(s)


def test_space_size_matches_closed_form_and_order_of_magnitude():
    # per node: C(n+2,2) input pairs * 7^2 ops -> (1*3*6*10 * 7^8)^2
    assert SPACE_SIZE == (180 * 7 ** 8) ** 2
    assert 1.0e18 < SPACE_SIZE < 1.2e18          # the "~10^18" of the benchmark


def test_ops_are_the_seven_darts_primitives_without_none():
    assert OPS == ("max_pool_3x3", "avg_pool_3x3", "skip_connect", "sep_conv_3x3",
                   "sep_conv_5x5", "dil_conv_3x3", "dil_conv_5x5")
    assert "none" not in OPS


def test_random_architectures_valid_and_roundtrip():
    rng = RNG(1)
    for _ in range(500):
        a = random_architecture(rng)
        assert len(a) == N_GENES and is_valid(a)
        g = decode(a)
        assert isinstance(g, Genotype)
        assert len(g.normal) == len(g.reduce) == 8
        assert g.normal_concat == g.reduce_concat == [2, 3, 4, 5]
        assert encode(g) == a


def test_decode_layout_by_hand():
    a = [0, 3, 1, 0] * 1 + [0, 4, 2, 1] + [1, 2, 3, 5] + [0, 6, 4, 2]   # normal cell
    a = tuple(a + a)
    g = decode(a)
    assert g.normal[0] == ("sep_conv_3x3", 0) and g.normal[1] == ("max_pool_3x3", 1)
    assert g.normal[2] == ("sep_conv_5x5", 0) and g.normal[3] == ("avg_pool_3x3", 2)
    assert g.normal[6] == ("dil_conv_5x5", 0) and g.normal[7] == ("skip_connect", 4)


def test_encode_sorts_input_pair_and_keeps_ops_attached():
    a = random_architecture(RNG(2))
    g = decode(a)
    swapped = list(g.normal)
    swapped[2], swapped[3] = swapped[3], swapped[2]          # swap node 1's two items
    g2 = Genotype(swapped, g.normal_concat, g.reduce, g.reduce_concat)
    assert encode(g2) == a


@pytest.mark.parametrize("mutate_fn,needle", [
    (lambda g: g[:-1], "length"),
    (lambda g: g + (0,), "length"),
    (lambda g: g[:2] + (0,) + g[3:], "input_a < input_b"),        # node0 inputs (0,0)
    (lambda g: g[:2] + (5,) + g[3:], "outside"),                  # input 5 at node 0
    (lambda g: g[:1] + (7,) + g[2:], "ops"),
    (lambda g: g[:1] + (-1,) + g[2:], "ops"),
])
def test_invalid_rejected_with_reason(mutate_fn, needle):
    base = tuple([0, 0, 1, 0] + [0, 0, 1, 0] + [0, 0, 1, 0] + [0, 0, 1, 0]) * 2
    assert is_valid(base)
    bad = mutate_fn(base)
    assert not is_valid(bad)
    assert any(needle in e for e in validity_errors(bad))
    with pytest.raises(ValueError):
        as_arch(bad)


def test_type_rejections():
    base = list(random_architecture(RNG(3)))
    assert not is_valid(None) and not is_valid("x" * 32) and not is_valid(5)
    assert not is_valid(np.zeros((2, 16), dtype=int))
    assert not is_valid([float(v) for v in base])
    assert not is_valid([True] + base[1:])
    assert is_valid(np.array(base, dtype=np.int64))


def test_node_input_ranges_enforced_per_node():
    # node 1 may read states 0..2 only
    a = list(random_architecture(RNG(4)))
    a[4:8] = [0, 0, 3, 0]
    assert not is_valid(a)
    a[4:8] = [1, 0, 2, 0]
    assert is_valid(a)


def test_encode_rejects_outside_darts_space():
    a = random_architecture(RNG(5))
    g = decode(a)
    with pytest.raises(ValueError):
        encode(Genotype(g.normal, [2, 3, 4], g.reduce, g.reduce_concat))
    with pytest.raises(ValueError):
        encode(Genotype(g.normal[:-1], g.normal_concat, g.reduce, g.reduce_concat))
    bad = list(g.normal)
    bad[0] = ("none", 0)
    with pytest.raises(ValueError):
        encode(Genotype(bad, g.normal_concat, g.reduce, g.reduce_concat))
    dup = list(g.normal)
    dup[1] = (dup[1][0], dup[0][1])                         # both inputs of node 0 equal
    with pytest.raises(ValueError):
        encode(Genotype(dup, g.normal_concat, g.reduce, g.reduce_concat))


def test_genes_per_node():
    assert GENES_PER_NODE == 4
