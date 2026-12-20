"""T10: ZC-Rank respects the budget, is reproducible and logs scored/queried counts."""
import numpy as np
import pytest

from src.baselines import run_zc_rank
from src.representation import SPACE_SIZE, from_index, is_connected, make_rngs
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger

SCORES = np.random.default_rng(123).normal(size=SPACE_SIZE)


def go(seed=0, scores=SCORES, cache_enabled=True, **kw):
    ev, lg = CountingEvaluator(cache_enabled=cache_enabled), ListLogger()
    out = run_zc_rank({"seed": seed, "cache_enabled": cache_enabled, **kw}, ev, make_rngs(seed), lg, scores)
    return out, ev, lg.records


def test_budget_respected_and_counts_logged_separately():
    out, ev, records = go()
    assert out["achieved_unique"] == ev.n_unique() == 1000
    assert out["stopped_by"] == "max_unique"
    assert out["n_scored"] == 5000 and records[0]["n_scored"] == 5000
    assert 1000 <= out["n_queried"] <= 5000
    assert len(out["history"]["index"]) == 1000


def test_same_seed_same_run_different_seed_different_run():
    a, _, _ = go(seed=5, max_unique=200)
    b, _, _ = go(seed=5, max_unique=200)
    c, _, _ = go(seed=6, max_unique=200)
    assert a["history"] == b["history"]
    assert a["history"] != c["history"]


def test_architectures_are_queried_best_score_first():
    out, ev, _ = go(seed=3, max_unique=100, repair_enabled=False)
    sampled = make_rngs(3).variation.choice(SPACE_SIZE, size=5000, replace=False)
    expected = [int(i) for i in sampled[np.lexsort((sampled, -SCORES[sampled]))]
                if is_connected(from_index(int(i)))][:100]
    from src.representation import to_index
    assert [to_index(a) for a in ev.evaluated[:100]] == expected


def test_scoring_cost_is_outside_the_query_budget():
    out, ev, _ = go(seed=1, max_unique=50)
    assert out["n_scored"] == 5000 and ev.n_unique() == 50


def test_repair_changes_nothing_when_all_cells_are_connected():
    out, _, _ = go(seed=2, max_unique=300)
    assert out["n_repair_failed"] == 0


def test_rejects_scores_of_the_wrong_shape():
    with pytest.raises(ValueError):
        go(scores=np.zeros(10))
