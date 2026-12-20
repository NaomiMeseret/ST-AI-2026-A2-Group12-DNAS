import numpy as np, pytest
from analysis.metrics import *

UNIT = {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 1}  # scaling = identity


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
    r = {"f1_min": 0.1, "f1_max": 0.9, "f2_min": 10, "f2_max": 210}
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


REC = [{"index": 1, "encoding": [1, 1, 1, 1, 1, 1], "objectives": [0.2, 0.9], "feasible": True},
       {"index": 2, "encoding": [0, 0, 0, 0, 0, 0], "objectives": [0.5, 0.5], "feasible": False},
       {"index": 3, "encoding": [2, 2, 2, 2, 2, 2], "objectives": [0.9, 0.1], "feasible": True}]


def test_exact_front_records_give_same_metrics_as_arrays():
    arr = [r["objectives"] for r in REC]
    assert hv_fraction(arr[:2], REC, UNIT) == pytest.approx(hv_fraction(arr[:2], arr, UNIT))
    assert igd(arr[:2], REC, UNIT) == pytest.approx(igd(arr[:2], arr, UNIT))


def test_infeasible_on_front_is_reported():
    assert [r["index"] for r in infeasible_on_front(REC)] == [2]