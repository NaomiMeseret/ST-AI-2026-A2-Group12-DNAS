import numpy as np, pytest
from analysis.metrics import *

UNIT = {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 1}  # scaling = identity


def test_hv_hand_worked():
    assert hypervolume_2d([(0.2, 0.6), (0.5, 0.3), (0.8, 0.1)]) == pytest.approx(0.69)  # 0.15+0.24+0.30


def test_hv_ignores_dominated_and_duplicates():
    a = hypervolume_2d([(0.2, 0.6), (0.5, 0.3), (0.8, 0.1)])
    assert a == pytest.approx(hypervolume_2d([(0.2, 0.6), (0.5, 0.3), (0.8, 0.1), (0.6, 0.6), (0.5, 0.3)]))


def test_hv_fraction():
    ex = [(0.2, 0.6), (0.5, 0.3), (0.8, 0.1)]
    assert hv_fraction(ex, ex, UNIT) == pytest.approx(1.0)
    assert hv_fraction(ex[:2], ex, UNIT) == pytest.approx((0.3 * 0.5 + 0.6 * 0.8) / 0.69)


def test_igd_hand_worked_and_dedupes():
    ex = [(0.0, 1.0), (1.0, 0.0)]
    assert igd(ex, ex, UNIT) == 0.0
    assert igd([(0.0, 1.0)], ex, UNIT) == pytest.approx(np.sqrt(2) / 2)
    assert igd([(0.0, 1.0)], ex + [(0.0, 1.0)], UNIT) == pytest.approx(np.sqrt(2) / 2)


def test_scaling_uses_given_ranges_not_run_data():
    r = {"f1_min": 0.1, "f1_max": 0.9, "f2_min": 10, "f2_max": 210}
    assert scale([(0.5, 110)], r)[0] == pytest.approx([0.5, 0.5])


def _h(*items):
    return [{"key": k, "f1": a, "f2": b} for k, a, b in items]


H = _h(("a", .5, .5), ("a", .5, .5), ("b", .2, .9), ("c", .9, .1))


def test_checkpoint_unique_vs_calls():
    p, ok = evaluated_at_checkpoint(H, 2, "unique"); assert ok and len(p) == 3
    p, ok = evaluated_at_checkpoint(H, 2, "calls"); assert ok and len(p) == 2


def test_checkpoint_not_reached():
    assert not evaluated_at_checkpoint(H, 5, "unique")[1]


REC = [{"index": 1, "encoding": [1] * 6, "f1": 0.2, "f2": 0.9, "feasible": True},
       {"index": 2, "encoding": [0] * 6, "f1": 0.5, "f2": 0.5, "feasible": False},
       {"index": 3, "encoding": [2] * 6, "f1": 0.9, "f2": 0.1, "feasible": True}]


def test_exact_front_records_match_arrays():
    arr = [(r["f1"], r["f2"]) for r in REC]
    assert hv_fraction(arr[:2], REC, UNIT) == pytest.approx(hv_fraction(arr[:2], arr, UNIT))
    assert igd(arr[:2], REC, UNIT) == pytest.approx(igd(arr[:2], arr, UNIT))


def test_infeasible_on_front_reported():
    assert [r["index"] for r in infeasible_on_front(REC)] == [2]


def test_metrics_at_full_front_is_perfect():
    h = _h(("a", .2, .9), ("b", .5, .5), ("c", .9, .1))
    m = metrics_at(h, 3, REC, UNIT)
    assert m["hv_frac"] == pytest.approx(1.0) and m["igd"] == 0.0