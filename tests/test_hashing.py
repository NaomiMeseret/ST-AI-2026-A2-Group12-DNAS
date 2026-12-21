"""A1: canonical hash and representative."""
from collections import Counter
from itertools import product

import numpy as np
import pytest

from src.hashing import canonical_form, canonical_hash, canonical_representative, class_count
from src.representation import is_connected
from tests.hashing_bruteforce import EDGES, NO_PATH, brute_partition, path_edges

ALL = list(product(range(5), repeat=6))


@pytest.fixture(scope="module")
def brute():
    return brute_partition()


@pytest.fixture(scope="module")
def fast():
    return {x: canonical_hash(x) for x in ALL}


def test_same_partition_as_the_independent_brute_force(brute, fast):
    # not only the same number of classes: the same grouping of every encoding
    pairs = {(fast[x], str(brute[x])) for x in ALL}
    assert len(pairs) == len({h for h in fast.values()}) == len({str(k) for k in brute.values()})
    by_hash = {}
    for x in ALL:
        by_hash.setdefault(fast[x], set()).add(str(brute[x]))
    assert all(len(v) == 1 for v in by_hash.values())


def test_class_count_is_reported_and_stable(brute):
    n = class_count()
    print(f"\nclass count: {n} classes for 15,625 encodings")
    assert n == len({str(k) for k in brute.values()}) == 8765


def test_class_sizes_cover_every_encoding(fast):
    sizes = Counter(fast.values())
    assert sum(sizes.values()) == 15625 and len(sizes) == class_count()


def test_plan_example_a_same_class_when_edge_1_2_is_absent():
    a = (3, 0, 0, 0, 1 + 1, 0)       # conv3x3 on 0->1 and conv1x1 on 1->3 (code 2), rest none
    b = (0, 3, 0, 0, 0, 2)           # conv3x3 on 0->2 and conv1x1 on 2->3
    assert canonical_hash(a) == canonical_hash(b)
    assert canonical_representative(a) == canonical_representative(b) == b


def test_plan_example_b_dead_node_removes_the_edge():
    # conv3x3 on 0->1, edges 1->2 and 1->3 both none: node 1 cannot reach node 3
    dead = (3, 0, 0, 0, 0, 0)
    with_output = (3, 0, 0, 1, 0, 0)               # plus skip on 0->3
    only_skip = (0, 0, 0, 1, 0, 0)
    assert canonical_hash(with_output) == canonical_hash(only_skip)
    assert canonical_form(dead) == canonical_form((0,) * 6)


def test_no_path_cells_form_one_class_with_constant_hash_and_representative(fast):
    members = [x for x in ALL if not is_connected(x)]
    assert len(members) == 341
    assert {fast[x] for x in members} == {canonical_hash((0,) * 6)}
    assert {canonical_representative(x) for x in members} == {(0,) * 6}
    assert sum(1 for x in ALL if fast[x] == canonical_hash((0,) * 6)) == 341
    assert canonical_form((0,) * 6) == canonical_form((4, 4, 4, 0, 0, 0))   # the all-none cell


def test_edge_1_2_surviving_fixes_the_node_order():
    a = (2, 0, 3, 0, 0, 1)   # 0->1 conv1x1, 1->2 conv3x3, 2->3 skip
    b = (1, 0, 3, 0, 0, 2)   # same shape, operations on the two end edges exchanged
    assert canonical_hash(a) != canonical_hash(b)
    assert canonical_hash(a) == canonical_hash(a)


def test_single_surviving_intermediate_node_is_relabelled_to_node_1():
    via1 = (3, 0, 0, 0, 1, 0)
    via2 = (0, 3, 0, 0, 0, 1)
    assert canonical_form(via1) == canonical_form(via2)
    assert canonical_form(via1)[0][0:2] in {(0, 1), (1, 3)}


def test_label_distinctness_skip_is_not_contracted():
    # a skip connection on 0->1->3 is NOT the same class as a direct edge 0->3
    assert canonical_hash((1, 0, 0, 0, 1, 0)) != canonical_hash((0, 0, 0, 1, 0, 0))
    labels = {canonical_hash((0, 0, 0, c, 0, 0)) for c in range(1, 5)}
    assert len(labels) == 4


def test_idempotence_and_representative_properties(fast):
    for x in ALL:
        r = canonical_representative(x)
        assert canonical_representative(r) == r
        assert canonical_hash(r) == fast[x]
        assert r <= x                       # smallest encoding of the class (lexicographic)


def test_invariance_under_permitted_relabelling():
    for x in ALL:
        if x[2] == 0:                       # edge 1->2 absent: nodes 1 and 2 are interchangeable
            swapped = (x[1], x[0], 0, x[3], x[5], x[4])
            assert canonical_hash(swapped) == canonical_hash(x)


def test_invariance_to_operations_on_removed_edges():
    checked = 0
    for x in ALL:
        edges = path_edges(x)
        if edges is None:
            continue
        keep = {(u, v) for u, v, _ in edges}
        for k, (e, c) in enumerate(zip(EDGES, x)):
            if c != 0 and e not in keep:    # a labelled edge that pruning removes
                for new in range(1, 5):
                    y = x[:k] + (new,) + x[k + 1:]
                    assert canonical_hash(y) == canonical_hash(x)
                    checked += 1
    assert checked > 0


def test_hash_is_deterministic_and_draws_no_random_numbers():
    before = np.random.get_state()[1].copy()
    h = [canonical_hash(x) for x in ALL[:2000]]
    assert h == [canonical_hash(x) for x in ALL[:2000]]
    assert np.array_equal(before, np.random.get_state()[1])
    assert all(len(v) == 16 for v in h)


def test_equivalent_input_containers_have_the_same_canonical_identity():
    arch = (3, 0, 0, 0, 2, 0)
    equivalent_inputs = [list(arch), arch, np.asarray(arch, dtype=np.int64)]
    assert {canonical_form(x) for x in equivalent_inputs} == {canonical_form(arch)}
    assert {canonical_hash(x) for x in equivalent_inputs} == {canonical_hash(arch)}
    assert {canonical_representative(x) for x in equivalent_inputs} == {
        canonical_representative(arch)
    }


def test_invalid_input_is_rejected():
    for bad in [(1, 2, 3), (5, 0, 0, 0, 0, 0), (1.5, 0, 0, 0, 0, 0), (-1, 0, 0, 0, 0, 0), None]:
        with pytest.raises((ValueError, TypeError)):
            canonical_hash(bad)
