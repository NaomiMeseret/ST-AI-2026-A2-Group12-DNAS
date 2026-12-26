import numpy as np
import pytest

from src.benchmarks.nasbench301 import FlopsConfig, count_flops, layer_table, random_architecture
from src.benchmarks.nasbench301.flops import per_op_flops


def uniform(op, a_b=((0, 1), (0, 1), (0, 1), (0, 1))):
    """Same op everywhere; inputs (0,1) at every node."""
    blocks = []
    for a, b in a_b:
        blocks += [a, op, b, op]
    return tuple(blocks + blocks)


def test_all_pooling_equals_hand_computed_skeleton():
    """Pools have no MACs, so only stem, preprocessing and classifier remain.
    Hand computation, C=32, 8 cells (reductions at cells 2 and 5), 32x32:
      stem 3->96 3x3 @32x32
      cell0 (C=32):  pre0 96->32, pre1 96->32, @32x32
      cell1 (C=32):  pre0 96->32 ... wait c_pp=96, c_p=128 -> see code below
    The arithmetic is spelled out here independently of layer_table."""
    cfg = FlopsConfig()
    hw = lambda h: h * h
    total = 3 * 96 * 9 * hw(32)                      # stem
    # (c_pp, c_p, C, h_pp, h_p, reduction_prev, h_out)
    cells = [
        (96, 96, 32, 32, 32, False, 32),
        (96, 128, 32, 32, 32, False, 32),
        (128, 128, 64, 32, 32, False, 16),           # reduction
        (128, 256, 64, 32, 16, True, 16),
        (256, 256, 64, 16, 16, False, 16),
        (256, 256, 128, 16, 16, False, 8),           # reduction
        (256, 512, 128, 16, 8, True, 8),
        (512, 512, 128, 8, 8, False, 8),
    ]
    for c_pp, c_p, C, h_pp, h_p, rp, h_out in cells:
        total += c_p * C * hw(h_p)                   # preprocess1
        if rp:
            total += 2 * c_pp * (C // 2) * hw(h_pp // 2)
        else:
            total += c_pp * C * hw(h_pp)
    total += 512 * 10                                # classifier (4*128 channels)
    assert count_flops(uniform(0), cfg) == pytest.approx(total / 1_000_000.0)


@pytest.mark.parametrize("op", range(7))
def test_table_equals_closed_form_sum_of_edges(op):
    """The explicit layer table must equal skeleton + sum over edges of per_op_flops."""
    base = sum(r["macs"] for r in layer_table(uniform(0)))  # pooling cells: skeleton only
    a = uniform(op)
    from src.benchmarks.nasbench301 import OPS, decode
    cfg = FlopsConfig()
    expected = base
    g = decode(a)
    chans = [32, 32, 64, 64, 64, 128, 128, 128]
    h_out = [32, 32, 16, 16, 16, 8, 8, 8]
    h_in = [32, 32, 32, 32, 16, 16, 16, 8]
    red = {2, 5}
    for i in range(cfg.layers):
        pairs = g.reduce if i in red else g.normal
        for name, inp in pairs:
            stride = 2 if i in red and inp < 2 else 1
            expected += per_op_flops(name, chans[i], stride, h_out[i])
    assert count_flops(a) == pytest.approx(expected / 1_000_000.0)


def test_stride2_edges_only_in_reduction_cells():
    # skip_connect costs C^2 HW only where an input-state edge sits in a reduction cell
    n = uniform(2)
    base = count_flops(uniform(0))
    rows = [r for r in layer_table(n) if "skip_connect" in r["name"]]
    assert rows and all(r["kernel"] == 1 for r in rows)
    assert all(".fr" not in r["name"] for r in rows)
    # 2 reduction cells x 4 nodes x 2 edges, but only edges reading states 0/1 are stride 2
    assert count_flops(n) > base


def test_monotone_in_operation_cost():
    f = [count_flops(uniform(op)) for op in range(7)]
    assert f[0] == f[1] < f[2]                 # pools < skip (stride-2 factorised reduce)
    assert f[3] < f[4]                         # sep 3x3 < sep 5x5
    assert f[5] < f[4]                         # dil 3x3 < sep 5x5
    assert f[5] < f[6] < f[4]                  # dil 3x3 < dil 5x5 < sep 5x5


def test_deterministic_cached_and_depends_on_config():
    a = random_architecture(np.random.default_rng(0))
    assert count_flops(a) == count_flops(list(a))
    assert count_flops(a, FlopsConfig(init_channels=16)) < count_flops(a)
    assert count_flops(a, FlopsConfig(layers=20, init_channels=36)) > count_flops(a)


def test_config_validation():
    with pytest.raises(ValueError):
        FlopsConfig(layers=2)
    with pytest.raises(ValueError):
        FlopsConfig(init_channels=15)


def test_flops_positive_float_and_plausible_range():
    rng = np.random.default_rng(1)
    vals = [count_flops(random_architecture(rng)) for _ in range(300)]
    assert all(isinstance(v, float) and v > 0 for v in vals)
    assert 50.0 < min(vals) and max(vals) < 1_500.0   # MFLOPs, 8 cells, C=32


def test_flops_are_reported_in_millions_of_one_mac_flops():
    arch = uniform(0)
    raw_macs = sum(row["macs"] for row in layer_table(arch))
    assert count_flops(arch) == pytest.approx(raw_macs / 1_000_000.0)
