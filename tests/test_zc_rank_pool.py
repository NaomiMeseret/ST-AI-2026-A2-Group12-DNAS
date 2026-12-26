import numpy as np

from src.hashing import canonical_hash, class_count
from src.representation import SPACE_SIZE, from_index, is_connected, make_rngs


def test_zc_candidate_pool_supports_5000_classes_for_all_configured_seeds():
    assert class_count() == 8765
    architectures = [from_index(i) for i in range(SPACE_SIZE)]
    keys = [canonical_hash(arch) for arch in architectures]
    connected = [is_connected(arch) for arch in architectures]
    counts_5000, counts_10000 = [], []
    for seed in range(30):
        for size, counts in ((5_000, counts_5000), (10_000, counts_10000)):
            sampled = make_rngs(seed).variation.choice(SPACE_SIZE, size=size, replace=False)
            counts.append(len({keys[int(index)] for index in sampled if connected[int(index)]}))
    assert min(counts_5000) >= 1000
    assert min(counts_10000) >= 5000
