"""T12: every method is run under the same rules (owner: Meklit).

The runs use the real configs in configs/revision/cifar10/ and the fake
evaluator, so the checks are about the PROTOCOL (docs/protocol.md), not about
benchmark values. They check that, for NSGA-II-Repair, Random Search, REA,
MOEA/D and ZC-Rank:

  1. every proposal goes through the one shared processing function;
  2. the budget (1,000 unique evaluations, or 1,000 calls with the cache off)
     and the 10,000-proposal safeguard work the same way;
  3. population methods start from the same unrepaired 40 architectures;
  4. repair (on or off) behaves the same way and is counted the same way;
  5. nothing in the search code reads the exact front or test accuracy;
  6. the same seed gives the same run, and different seeds give different runs.
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from src.baselines import run_moead, run_random_search, run_regularized_evolution, run_zc_rank
from src.baselines.moead_shared import closing_record, shared_process_fn
from src.proposal import ProposalCounters, Status
from src.proposal import process_proposal as real_process_proposal
from src.representation import (SPACE_SIZE, initial_population, is_connected, make_rngs,
                                population_hash, population_to_indices, to_index)
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "revision" / "cifar10"
MU = 40
METHODS = ("nsga2", "random_search", "rea", "moead", "zc_rank")
CONFIG_OF = {"nsga2": "nsga2_repair", "random_search": "random_search", "rea": "rea",
             "moead": "moead", "zc_rank": "zc_rank"}
# Where each method looks up the shared function (the name it imported).
SPY_TARGET = {
    "nsga2": "src.search.process_proposal",
    "random_search": "src.baselines.random_search.process_proposal",
    "rea": "src.baselines.regularized_evolution.process_proposal",
    "zc_rank": "src.baselines.zc_rank.process_proposal",
    "moead": "src.baselines.moead_shared.process_proposal",
}
POPULATION_METHODS = ("nsga2", "rea", "moead")   # RS and ZC-Rank have no initial population
NON_RUN_KEYS = ("seeds", "output_dir", "dataset")
COUNTER_NAMES = [f.name for f in fields(ProposalCounters)]
SCORES = np.random.default_rng(123).normal(size=SPACE_SIZE)


@dataclass
class Run:
    method: str
    out: dict
    ev: CountingEvaluator
    records: list
    counters: dict
    calls: list          # (proposal, ProposalResult) for every call of the shared function

    @property
    def header(self):
        return self.records[0]

    @property
    def n_initial(self):
        return MU if self.method in POPULATION_METHODS else 0

    @property
    def accepted(self):
        return [res.arch for _, res in self.calls if res.status is Status.EVALUATED]


def config_name(method: str, overrides: dict) -> str:
    """NSGA-II ties its variant name to its switches, so use the matching config file."""
    if method == "nsga2":
        if overrides.get("cache_enabled") is False:
            return "nsga2_cache_off"
        if overrides.get("repair_enabled") is False:
            return "nsga2_no_repair"
    return CONFIG_OF[method]


def load_config(method: str, overrides: dict | None = None) -> dict:
    cfg = json.loads((CONFIG_DIR / f"{config_name(method, overrides or {})}.json").read_text())
    return {k: v for k, v in cfg.items() if k not in NON_RUN_KEYS}


@lru_cache(maxsize=None)
def _run(method: str, seed: int, overrides: tuple) -> Run:
    cfg = {**load_config(method, dict(overrides)), "seed": seed, **dict(overrides)}
    ev = CountingEvaluator(cache_enabled=cfg.get("cache_enabled", True))
    lg, rngs, calls = ListLogger(), make_rngs(seed), []

    def spy(*args, **kwargs):
        res = real_process_proposal(*args, **kwargs)
        calls.append((tuple(int(v) for v in args[0]), res))
        return res

    with mock.patch(SPY_TARGET[method], spy):
        if method == "nsga2":
            out = run_nsga2(cfg, ev, rngs, lg)
        elif method == "random_search":
            out = run_random_search(cfg, ev, rngs, lg)
        elif method == "rea":
            out = run_regularized_evolution(cfg, ev, rngs, lg)
        elif method == "zc_rank":
            out = run_zc_rank(cfg, ev, rngs, lg, SCORES)
        else:
            counters = ProposalCounters()
            fn = shared_process_fn(repair_enabled=cfg["repair_enabled"],
                                   cache_enabled=cfg["cache_enabled"],
                                   repair_rng=rngs.repair, counters=counters)
            out = run_moead(cfg, ev, rngs, lg, process_fn=fn)
            lg.log(closing_record(out, counters, ev))
    final = lg.records[-1]
    counters = {k: int(final[k]) for k in COUNTER_NAMES}
    return Run(method, out, ev, lg.records, counters, calls)


def run(method, seed=0, **overrides) -> Run:
    return _run(method, seed, tuple(sorted(overrides.items())))


def indices(archs):
    return [to_index(a) for a in archs]


# ---------------------------------------------------------------------------
# 1. One shared processing function
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_every_proposal_goes_through_the_shared_function(method):
    r = run(method, max_unique=300)
    assert r.calls, "the method never called the shared processing function"
    # every architecture evaluated after the starting population was accepted by it, in order
    assert indices(r.ev.evaluated[r.n_initial:]) == indices(r.accepted)
    # and the proposal count in the log is exactly the number of calls plus the start
    assert r.out["total_proposals"] == len(r.calls) + r.n_initial


@pytest.mark.parametrize("method", METHODS)
def test_rejected_proposals_are_never_evaluated(method):
    """Invalid, failed-repair and duplicate proposals cost no evaluation."""
    r = run(method, max_unique=300)
    n_rejected = sum(res.status is not Status.EVALUATED for _, res in r.calls)
    assert len(r.ev.evaluated) == r.n_initial + len(r.calls) - n_rejected


# ---------------------------------------------------------------------------
# 2. Same budget and the same safeguard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_budget_is_1000_unique_evaluations(method):
    r = run(method)
    assert r.out["achieved_unique"] == r.ev.n_unique() == 1000
    assert len(r.records[-1]["history"]["index"]) == 1000
    assert r.out["stopped_by"] in ("max_unique", "max_generations")


@pytest.mark.parametrize("method", METHODS)
def test_safeguard_stops_every_method(method):
    r = run(method, max_proposals=120)
    assert r.out["stopped_by"] == "safeguard"
    assert r.out["total_proposals"] <= 120
    assert r.out["achieved_unique"] < 1000


@pytest.mark.parametrize("method", ["nsga2", "random_search", "rea", "zc_rank"])
def test_cache_off_budget_is_1000_benchmark_calls(method):
    r = run(method, cache_enabled=False)
    assert r.out["n_calls"] == r.ev.n_calls() == 1000
    assert r.counters["n_duplicates"] == 0
    assert r.out["achieved_unique"] <= 1000


@pytest.mark.parametrize("method", METHODS)
def test_cache_on_never_evaluates_an_architecture_twice(method):
    r = run(method)
    assert len(set(indices(r.ev.evaluated))) == len(r.ev.evaluated)
    assert r.ev.n_calls() == r.ev.n_unique()


# ---------------------------------------------------------------------------
# 3. Same unrepaired starting population
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 7])
def test_population_methods_start_from_the_same_40(seed):
    expected = initial_population(make_rngs(seed).init, MU)
    for method in POPULATION_METHODS:
        r = run(method, seed, max_unique=100)
        assert r.header["initial_population_hash"] == population_hash(expected), method
        assert r.header["initial_population"] == [int(i) for i in population_to_indices(expected)]
        assert indices(r.ev.evaluated[:MU]) == [int(i) for i in population_to_indices(expected)]


def test_different_seeds_start_differently():
    a = run("nsga2", 1, max_unique=100).header["initial_population_hash"]
    b = run("nsga2", 2, max_unique=100).header["initial_population_hash"]
    assert a != b


def _seed_with_disconnected_start():
    for seed in range(300):
        pop = initial_population(make_rngs(seed).init, MU)
        if any(not is_connected(tuple(int(v) for v in row)) for row in pop):
            return seed
    pytest.skip("no seed in 0..299 starts with a disconnected architecture")


@pytest.mark.parametrize("method", POPULATION_METHODS)
def test_starting_population_is_not_repaired_even_with_repair_on(method):
    seed = _seed_with_disconnected_start()
    r = run(method, seed, max_unique=100, repair_enabled=True)
    start = r.ev.evaluated[:MU]
    assert any(not is_connected(a) for a in start)
    assert r.header["initial_population"] == [int(i) for i in population_to_indices(
        initial_population(make_rngs(seed).init, MU))]


def test_repair_on_and_off_start_identically():
    on = run("nsga2", 3, max_unique=100, repair_enabled=True)
    off = run("nsga2", 3, max_unique=100, repair_enabled=False)
    assert on.header["initial_population_hash"] == off.header["initial_population_hash"]
    assert indices(on.ev.evaluated[:MU]) == indices(off.ev.evaluated[:MU])


# ---------------------------------------------------------------------------
# 4. Repair behaves and is counted the same way
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_repair_on_evaluates_no_disconnected_architecture_after_the_start(method):
    r = run(method)
    assert all(is_connected(a) for a in r.ev.evaluated[r.n_initial:])


@pytest.mark.parametrize("method", METHODS)
def test_repair_counters_add_up(method):
    r = run(method)
    c = r.counters
    assert c["n_infeasible"] > 0, "the run never met an infeasible proposal; the check is empty"
    assert c["n_repaired"] + c["n_repair_failed"] == c["n_infeasible"]
    assert c["n_repair_failed"] == 0          # on this space a repair always succeeds


@pytest.mark.parametrize("method", ["nsga2", "random_search", "rea", "moead", "zc_rank"])
def test_repair_off_counts_and_rejects_but_does_not_repair(method):
    r = run(method, repair_enabled=False)
    c = r.counters
    assert c["n_repaired"] == 0 and c["n_repair_failed"] == 0
    assert c["n_infeasible"] > 0
    assert all(is_connected(a) for a in r.ev.evaluated[r.n_initial:])


@pytest.mark.parametrize("method", ["random_search", "zc_rank"])
def test_repair_uses_its_own_random_stream(method):
    """Turning repair on or off must not change what the search proposes."""
    on = run(method, 4, max_unique=300, repair_enabled=True)
    off = run(method, 4, max_unique=300, repair_enabled=False)
    n = min(len(on.calls), len(off.calls), 250)
    assert n >= 100
    assert [p for p, _ in on.calls[:n]] == [p for p, _ in off.calls[:n]]


# ---------------------------------------------------------------------------
# 5. Nothing in the search code reads the exact front or test accuracy
# ---------------------------------------------------------------------------
SEARCH_DIRS = [ROOT / "src" / name for name in
               ("baselines", "operators", "selection", "representation", "archive",
                "hashing", "benchmark")]
FORBIDDEN_TEXT = ("exact_front", "processed/exact", "test_accuracy", "test-accuracy")


def _search_files():
    # Check the shared search path, which also serves the baseline runners.
    for base in SEARCH_DIRS:
        for path in sorted(base.rglob("*.py")):
            yield path
    yield ROOT / "src" / "search.py"
    yield ROOT / "src" / "proposal.py"
    for name in ("run_nsga2.py", "run_method.py", "run_sweep.py"):
        yield ROOT / "experiments" / name


def test_search_code_does_not_read_the_exact_front_or_test_accuracy():
    files = list(_search_files())
    assert len(files) > 15
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                names = []
            for name in names:
                assert not name.startswith(("analysis", "src.analysis")), f"{path.name} imports {name}"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in FORBIDDEN_TEXT:
                    assert bad not in node.value, f"{path.name} mentions {bad!r} in a string"


def test_no_method_evaluator_call_asks_for_test_accuracy():
    for path in _search_files():
        text = path.read_text(encoding="utf-8").lower()
        assert "test_acc" not in text, f"{path.name} refers to test accuracy"


# ---------------------------------------------------------------------------
# 6. Repeatable, and seeds matter
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_same_seed_same_run_different_seed_different_run(method):
    a = run(method, 5, max_unique=200)
    b = _run.__wrapped__(method, 5, (("max_unique", 200),))     # fresh run, not the cached one
    c = run(method, 6, max_unique=200)
    assert indices(a.ev.evaluated) == indices(b.ev.evaluated)
    assert a.counters == b.counters
    assert indices(a.ev.evaluated) != indices(c.ev.evaluated)


# ---------------------------------------------------------------------------
# 7. Same settings in every method's header
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_headers_record_the_shared_settings(method):
    cfg = run(method, max_unique=200).header["config"]
    assert cfg["max_proposals"] == 10000
    assert cfg["repair_enabled"] is True and cfg["cache_enabled"] is True
    assert cfg["pm"] == pytest.approx(1 / 6)
    if method != "zc_rank":
        assert cfg.get("mu", cfg.get("n_weights")) == MU
