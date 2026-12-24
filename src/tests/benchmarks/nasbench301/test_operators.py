import numpy as np
import pytest

from src.benchmarks.nasbench301 import (
    N_GENES, crossover, initial_population, is_valid, mutate, random_architecture, repair,
)
from src.benchmarks.nasbench301.encoding import node_slice


def rng(s=0):
    return np.random.default_rng(s)


def test_random_and_population_valid_distinct_reproducible():
    p1 = initial_population(rng(3), 40)
    p2 = initial_population(rng(3), 40)
    assert p1.shape == (40, N_GENES) and (p1 == p2).all()
    assert all(is_valid(r) for r in p1) and len({tuple(r) for r in p1}) == 40
    with pytest.raises(ValueError):
        initial_population(rng(), 0)


def test_random_sampling_covers_all_ops_and_inputs():
    r = rng(0)
    arr = np.array([random_architecture(r) for _ in range(2000)])
    ops = set(arr[:, 1::4].ravel()) | set(arr[:, 3::4].ravel())
    assert ops == set(range(7))
    assert set(arr[:, 16 + 12]) == {0, 1, 2, 3}     # node 3, first input
    assert set(arr[:, 16 + 14]) == {1, 2, 3, 4}     # node 3, second input
    assert set(arr[:, 0]) == {0} and set(arr[:, 2]) == {1}    # node 0 has the single pair (0,1)


def test_mutation_valid_and_changes_only_selected_blocks():
    r = rng(1)
    for _ in range(500):
        a = random_architecture(r)
        c = mutate(a, r, pm=0.25)
        assert is_valid(c)
        diff_blocks = {i // 4 for i in range(N_GENES) if a[i] != c[i]}
        assert len(diff_blocks) <= 8


def test_mutation_pm1_changes_every_block():
    r = rng(2)
    for _ in range(100):
        a = random_architecture(r)
        c = mutate(a, r, pm=1.0)
        assert all(a[i * 4:(i + 1) * 4] != c[i * 4:(i + 1) * 4] for i in range(8))


def test_mutation_pm0_and_disabled_do_not_change_or_draw():
    a = random_architecture(rng(3))
    g = rng(4)
    state = g.bit_generator.state
    assert mutate(a, g, enabled=False) is a and g.bit_generator.state == state
    c = mutate(a, g, pm=0.0)
    assert c == a


def test_mutation_expected_blocks_default():
    r = rng(5)
    a = random_architecture(r)
    n = [sum(a[i * 4:(i + 1) * 4] != mutate(a, r)[i * 4:(i + 1) * 4] for i in range(8)) for _ in range(3000)]
    assert np.mean(n) == pytest.approx(1.0, abs=0.1)


def test_mutation_arguments_checked():
    a = random_architecture(rng())
    with pytest.raises(ValueError):
        mutate(a, rng(), pm=1.5)
    with pytest.raises(ValueError):
        mutate((0,) * 32, rng())
    with pytest.raises(TypeError):
        mutate(a, 0)


def test_crossover_children_valid_and_genes_conserved():
    r = rng(6)
    for _ in range(500):
        p1, p2 = random_architecture(r), random_architecture(r)
        c1, c2 = crossover(p1, p2, r, pc=1.0)
        assert is_valid(c1) and is_valid(c2)
        for b in range(8):
            s = slice(b * 4, b * 4 + 4)
            assert {c1[s], c2[s]} == {p1[s], p2[s]}


def test_crossover_pc0_copies_and_draw_count():
    r = rng(7)
    p1, p2 = random_architecture(r), random_architecture(r)
    g, ref = rng(8), rng(8)
    assert crossover(p1, p2, g, pc=0.0) == (p1, p2)
    ref.random()
    assert g.bit_generator.state == ref.bit_generator.state          # exactly one draw
    with pytest.raises(ValueError):
        crossover(p1, (0,) * 32, r)


def test_repair_valid_unchanged_no_draw():
    a = random_architecture(rng(9))
    g = rng(10)
    state = g.bit_generator.state
    assert repair(a, g) == a and g.bit_generator.state == state


def test_repair_malformed():
    r = rng(11)
    a = list(random_architecture(r))
    a[0:4] = [1, 99, 1, -3]                  # node0: equal inputs 1 (clipped to 1), bad ops
    out = repair(a, r)
    assert is_valid(out) and out[1] == 6 and out[3] == 0
    f = [float(v) + 0.2 for v in random_architecture(r)]
    assert is_valid(repair(f, r))
    big = list(random_architecture(r))
    big[28] = 50                              # node 3 input clipped to 4
    assert is_valid(repair(big, r))
    for bad in (None, "abc", (1,) * 31, [float("nan")] * 32, [True] * 32, np.zeros((2, 16))):
        assert repair(bad, r) is None


def test_repair_always_valid_on_random_garbage():
    r = rng(12)
    for _ in range(300):
        junk = r.integers(-3, 12, size=32)
        assert is_valid(repair(junk, r))


def test_crossover_actually_swaps_blocks_about_half_the_time():
    r = rng(13)
    swapped = total = 0
    for _ in range(400):
        p1, p2 = random_architecture(r), random_architecture(r)
        c1, _c2 = crossover(p1, p2, r, pc=1.0)
        for b in range(8):
            s = slice(b * 4, b * 4 + 4)
            if p1[s] != p2[s]:
                total += 1
                swapped += c1[s] == p2[s]
    assert swapped / total == pytest.approx(0.5, abs=0.05)
