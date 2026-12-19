import numpy as np, pytest
from analysis.metrics import *

UNIT = {"err_min": 0, "err_max": 1, "flops_min": 0, "flops_max": 1}  # scaling = identity


def test_hv_hand_worked():
    # 0.3*0.5 + 0.3*0.8 + 0.3*1.0 = 0.69
    assert hypervolume_2d([(0.2, 0.6), (0.5, 0.3), (0.8, 0.1)]) == pytest.approx(0.69)


def test_hv_ignores_dominated_and_duplicates():
    a = hypervolume_2d([(0.2, 0.6), (0.5, 0.3), (0.8, 0.1)])
    b = hypervolume_2d([(0.2, 0.6), (0.5, 0.3), (0.8, 0.1), (0.6, 0.6), (0.5, 0.3)])
    assert a == pytest.approx(b)


def test_hv_fraction_exact_is_one_and_subset_below():
    ex = [(0.2, 0.6), (0.5, 0.3), (0.8, 0.1)]
    assert hv_fraction(ex, ex, UNIT) == pytest.approx(1.0)
    assert hv_fraction(ex[:2], ex, UNIT) == pytest.approx((0.3*0.5 + 0.6*0.8) / 0.69)


def test_igd_hand_worked():
    ex = [(0.0, 1.0), (1.0, 0.0)]
    assert igd(ex, ex, UNIT) == 0.0
    assert igd([(0.0, 1.0)], ex, UNIT) == pytest.approx(np.sqrt(2) / 2)  # (0 + sqrt2)/2


def test_igd_dedupes_equal_exact_vectors():
    ex = [(0.0, 1.0), (0.0, 1.0), (1.0, 0.0)]
    assert igd([(0.0, 1.0)], ex, UNIT) == pytest.approx(np.sqrt(2) / 2)


def test_scaling_uses_given_ranges_not_run_data():
    r = {"err_min": 0.1, "err_max": 0.9, "flops_min": 10, "flops_max": 210}
    assert scale([(0.5, 110)], r)[0] == pytest.approx([0.5, 0.5])


H = [{"arch": "a", "error": .5, "flops": .5}, {"arch": "a", "error": .5, "flops": .5},
     {"arch": "b", "error": .2, "flops": .9}, {"arch": "c", "error": .9, "flops": .1}]


def test_checkpoint_unique_vs_calls():
    p, ok = evaluated_at_checkpoint(H, 2, "unique"); assert ok and len(p) == 3  # duplicate kept in log, not counted
    p, ok = evaluated_at_checkpoint(H, 2, "calls"); assert ok and len(p) == 2


def test_checkpoint_not_reached_flag():
    _, ok = evaluated_at_checkpoint(H, 5, "unique"); assert not ok


def test_metrics_at_runs():
    ex = [(.2, .9), (.5, .5), (.9, .1)]
    m = metrics_at(H, 3, ex, UNIT)
    assert m["hv_frac"] == pytest.approx(1.0) and m["igd"] == 0.0