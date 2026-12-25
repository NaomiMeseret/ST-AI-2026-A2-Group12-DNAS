import numpy as np
import pytest

from src.archive import ClassBudgetWrapper
from src.baselines import moead, regularized_evolution as rea
from src.baselines.moead_shared import shared_process_fn
from src.proposal import ProposalCounters
from src.representation import make_rngs
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


A = (0, 0, 0, 1, 0, 0)
B = (0, 0, 0, 2, 0, 0)
C = (0, 0, 0, 3, 0, 0)


def config():
    return dict(seed=0, mu=2, n_weights=2, neighbourhood=2, max_unique=3,
                max_proposals=10, budget_unit="canonical_class", max_generations=1)


def test_rea_reuses_record_and_ages(monkeypatch):
    monkeypatch.setattr(rea, "initial_population", lambda *args: np.array([A, B]))
    children = iter([A, C])
    monkeypatch.setattr(rea, "mutate", lambda *args, **kwargs: next(children))
    seen = []
    winner = rea.tournament_winner

    def spy(members, *args):
        seen.append([m[0] for m in members])
        return winner(members, *args)

    monkeypatch.setattr(rea, "tournament_winner", spy)
    base = CountingEvaluator()
    out = rea.run_regularized_evolution(config(), base, make_rngs(0), ListLogger())
    assert seen == [[A, B], [B, A]]
    assert out["n_calls"] == out["achieved_unique"] == len(base.evaluated) == 3
    assert out["n_duplicates"] == out["archive"]["cache_hits"] == 1
    assert out["archive"]["raw_proposals"] == 4
    assert len(out["history"]["index"]) == 3
    assert out["stopped_by"] == "max_unique"


def test_moead_reuses_record_and_replaces_neighbours(monkeypatch):
    monkeypatch.setattr(moead, "initial_population", lambda *args: np.array([A, B]))
    monkeypatch.setattr(moead, "crossover", lambda a, b, *args, **kwargs: (a, b))
    children = iter([A, C])
    monkeypatch.setattr(moead, "mutate", lambda *args, **kwargs: next(children))
    monkeypatch.setattr(moead, "tchebycheff", lambda *args: 0.0)
    base = CountingEvaluator()
    out = moead.run_moead(config(), base, make_rngs(0), ListLogger())
    assert out["n_calls"] == out["achieved_unique"] == len(base.evaluated) == 3
    assert out["n_duplicates"] == out["archive"]["cache_hits"] == 1
    assert out["n_replacements"] == 4
    assert len(out["history"]) == 3
    assert out["stopped_by"] == "max_unique"


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("runner", [rea.run_regularized_evolution, moead.run_moead])
def test_class_budget_seeded_and_not_double_wrapped(seed, runner):
    cfg = {**config(), "max_unique": 12, "max_proposals": 500}
    def run():
        ev = ClassBudgetWrapper(CountingEvaluator(), 12, max_raw_proposals=500)
        result = runner(cfg, ev, make_rngs(seed), ListLogger())
        ev.check_identities()
        return result
    a, b = run(), run()
    assert a["achieved_unique"] == b["achieved_unique"] == 12
    assert a["n_calls"] == 12
    assert a["total_proposals"] == b["total_proposals"]
    assert a["archive"] == b["archive"]
    assert str(a["history"]) == str(b["history"])


@pytest.mark.parametrize("variant", ["rea", "moead"])
def test_method_and_sweep_use_same_class_budget(monkeypatch, tmp_path, variant):
    import experiments.run_method as method
    import experiments.run_sweep as sweep
    import src.benchmark

    cfg = {**config(), "max_unique": 100, "max_proposals": 1000,
           "variant": variant, "repair_enabled": True,
           "cache_enabled": True, "pc": 0.9, "pm": 1 / 6}
    monkeypatch.setattr(method, "make_evaluator", lambda *args: CountingEvaluator())
    expected = method.run_one(cfg, 0, "cifar10", None, ListLogger(), None)
    monkeypatch.setattr(src.benchmark, "Evaluator", lambda **kwargs: CountingEvaluator())
    monkeypatch.setattr(sweep, "build_config", lambda *args, **kwargs: dict(cfg))
    assert sweep.main(["--benchmark", "nasbench201", "--method", variant,
                       "--budget", "100", "--seeds", "0", "--output", str(tmp_path)]) == 0
    import json
    path = tmp_path / f"nasbench201/cifar10/{variant}/budget_100/seed_00.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    actual = next(r for r in reversed(records) if "archive" in r)
    assert actual["archive"]["unique_evaluations"] == expected["archive"]["unique_evaluations"] == 100
    assert actual["n_calls"] == expected["n_calls"]


def test_shared_process_requires_explicit_reuse_for_phase3():
    rngs = make_rngs(0)
    fn = shared_process_fn(repair_enabled=True, cache_enabled=True,
                           repair_rng=rngs.repair, counters=ProposalCounters())
    with pytest.raises(ValueError, match="cache-reusing"):
        moead.run_moead(config(), CountingEvaluator(), rngs, ListLogger(), process_fn=fn)
