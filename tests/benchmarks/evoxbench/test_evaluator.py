"""EvoX adapter tests against a fake that mimics the reported v1.0.5 behaviour."""
import random
import sys
import types

import numpy as np
import pytest

from src.benchmarks.evoxbench import EvoXEvaluator, load_official_benchmark
from src.benchmarks.evoxbench import evaluator as ev
from src.benchmarks.evoxbench.evaluator import EvoXBenchError, seed_for


class FakeBench:
    """evaluate(X, true_eval, normalized_objectives): X holds indices 0..7.
    true_eval=False picks one of three stored validation runs at random (global numpy RNG)."""

    def __init__(self):
        self.calls = []

    def evaluate(self, X, true_eval=True, normalized_objectives=True):
        self.calls.append((np.array(X), true_eval, normalized_objectives))
        X = np.asarray(X)
        assert X.min() >= 0 and X.max() <= 7, "package takes indices, not widths"
        s = X.sum(axis=1).astype(float)
        run = np.random.randint(3, size=len(X)) if not true_eval else 0
        err = 60.0 - s + run * 0.7 + (5.0 if true_eval else 0.0)   # percent
        params = 0.1 + 0.05 * s
        flops = 5.0 + 3.0 * s
        out = np.stack([err, params, flops], axis=1)
        if normalized_objectives:
            out = out / out.max()
        return out


def test_indices_are_sent_and_flags_are_forwarded():
    b = FakeBench()
    e = EvoXEvaluator(b)
    e.evaluate((0, 1, 2, 3, 7))
    X, true_eval, norm = b.calls[0]
    assert X.tolist() == [[0, 1, 2, 3, 7]]
    assert true_eval is False and norm is False


def test_units_error_percent_to_fraction_flops_unchanged():
    e = EvoXEvaluator(FakeBench(), n_average=1)
    f1, f2 = e.evaluate((1, 1, 1, 1, 1))
    assert 0.0 < f1 < 1.0
    assert f2 == pytest.approx(5.0 + 3.0 * 5)           # millions, divisor 1.0
    raw = e.info((1, 1, 1, 1, 1))["raw_objectives"]
    assert raw["prediction_error"] / 100 == pytest.approx(f1)


def test_same_architecture_gives_same_value_across_evaluators_and_order():
    archs = [(0, 0, 0, 0, 0), (3, 4, 5, 6, 7), (7, 7, 7, 7, 7), (1, 2, 3, 4, 5)]
    a = EvoXEvaluator(FakeBench(), seed_base=5)
    b = EvoXEvaluator(FakeBench(), seed_base=5)
    va = [a.evaluate(x) for x in archs]
    vb = [b.evaluate(x) for x in reversed(archs)][::-1]
    assert va == vb


def test_unseeded_fake_is_actually_random_and_seed_base_changes_the_draw():
    outs = set()
    for sb in range(12):
        outs.add(EvoXEvaluator(FakeBench(), seed_base=sb).evaluate((2, 2, 2, 2, 2))[0])
    assert len(outs) > 1          # different seed bases reach different stored runs
    raws = {FakeBench().evaluate(np.array([[2, 2, 2, 2, 2]]), true_eval=False, normalized_objectives=False)[0, 0] for _ in range(40)}
    assert len(raws) > 1          # confirms the fake is noisy without our seeding


def test_query_does_not_disturb_global_rng_state():
    random.seed(11); np.random.seed(11)
    expected_py, expected_np = random.random(), np.random.random()
    random.seed(11); np.random.seed(11)
    EvoXEvaluator(FakeBench()).evaluate((4, 4, 4, 4, 4))
    assert random.random() == expected_py and np.random.random() == expected_np


def test_averaging_is_deterministic_and_close_to_the_mean_of_runs():
    e1 = EvoXEvaluator(FakeBench(), n_average=60)
    e2 = EvoXEvaluator(FakeBench(), n_average=60)
    x = (3, 3, 3, 3, 3)
    assert e1.evaluate(x) == e2.evaluate(x)
    s = sum(x)
    true_mean = (60.0 - s + 0.7) / 100             # runs 0,1,2 -> offsets 0, .7, 1.4
    assert e1.evaluate(x)[0] == pytest.approx(true_mean, abs=0.004)
    assert e1.n_backend_queries == 60 and e1.n_calls() == 1 and e1.n_trials(x) == 60


def test_cache_and_counters():
    b = FakeBench()
    e = EvoXEvaluator(b)
    e.evaluate((1, 2, 3, 4, 5)); e.evaluate((1, 2, 3, 4, 5))
    assert e.n_calls() == 1 and e.n_unique() == 1 and len(b.calls) == 1
    off = EvoXEvaluator(FakeBench(), cache_enabled=False)
    off.evaluate((1, 2, 3, 4, 5)); off.evaluate((1, 2, 3, 4, 5))
    assert off.n_calls() == 2 and off.n_unique() == 1


def test_true_eval_is_refused_unless_explicitly_allowed():
    with pytest.raises(ValueError, match="test accuracy"):
        EvoXEvaluator(FakeBench(), true_eval=True)
    EvoXEvaluator(FakeBench(), true_eval=True, allow_true_eval=True)


def test_normalized_objectives_are_refused():
    with pytest.raises(ValueError):
        EvoXEvaluator(FakeBench(), normalized_objectives=True)


def test_normalised_or_fractional_output_is_detected():
    class Norm(FakeBench):
        def evaluate(self, X, true_eval=False, normalized_objectives=False):
            return np.array([[0.31, 0.2, 0.4]])
    with pytest.raises(EvoXBenchError, match="normalised or fractional"):
        EvoXEvaluator(Norm()).evaluate((1, 1, 1, 1, 1))


def test_flag_passed_to_evaluate_only_if_supported():
    class Plain:
        def __init__(self): self.kw = None
        def evaluate(self, X, true_eval=False):
            self.kw = {"true_eval": true_eval}
            return np.array([[20.0, 1.0, 10.0]])
    p = Plain()
    EvoXEvaluator(p).evaluate((1, 1, 1, 1, 1))
    assert p.kw == {"true_eval": False}


def test_seed_for_is_stable_and_distinct():
    assert seed_for(0, (1, 2, 3, 4, 5)) == seed_for(0, (1, 2, 3, 4, 5))
    assert len({seed_for(0, (1, 2, 3, 4, 5), j) for j in range(20)}) == 20
    assert seed_for(0, (1, 2, 3, 4, 5)) != seed_for(1, (1, 2, 3, 4, 5))


def _install_fake_package(monkeypatch, tmp_path, factory_accepts_flag):
    seen = {}
    def c10mop(problem_id, normalized_objectives=True):
        seen["args"] = (problem_id, normalized_objectives); return FakeBench()
    def c10mop_noflag(problem_id):
        seen["args"] = (problem_id,); return FakeBench()
    pkg = types.ModuleType("evoxbench"); db = types.ModuleType("evoxbench.database")
    init = types.ModuleType("evoxbench.database.init")
    init.config = lambda d, p: seen.setdefault("config", (d, p))
    ts = types.ModuleType("evoxbench.test_suites")
    ts.c10mop = c10mop if factory_accepts_flag else c10mop_noflag
    for n, m in (("evoxbench", pkg), ("evoxbench.database", db), ("evoxbench.database.init", init),
                 ("evoxbench.test_suites", ts)):
        monkeypatch.setitem(sys.modules, n, m)
    (tmp_path / "db").mkdir(); (tmp_path / "data").mkdir()
    return seen


@pytest.mark.parametrize("flag", [True, False])
def test_factory_is_c10mop_3(monkeypatch, tmp_path, flag):
    seen = _install_fake_package(monkeypatch, tmp_path, flag)
    monkeypatch.delenv("EVOXBENCH_FACTORY", raising=False)
    bench = load_official_benchmark(tmp_path / "db", tmp_path / "data")
    assert isinstance(bench, FakeBench)
    assert seen["args"] == ((3, False) if flag else (3,))


def test_missing_resources_fail_clearly(monkeypatch, tmp_path):
    _install_fake_package(monkeypatch, tmp_path, True)
    with pytest.raises(FileNotFoundError):
        load_official_benchmark(tmp_path / "nope", tmp_path / "data")


def test_metadata_has_no_unverified_markers():
    e = EvoXEvaluator(FakeBench()); e.evaluate((1, 1, 1, 1, 1))
    text = str(e.run_metadata) + str(e.info((1, 1, 1, 1, 1)))
    assert "[verify" not in text
    assert e.run_metadata["true_eval"] is False and e.run_metadata["normalized_objectives"] is False
