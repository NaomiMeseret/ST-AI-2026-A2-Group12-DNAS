"""A4 integration of the archive and Naomi's constrained selection API."""
import numpy as np
import pytest

import src.search as search_module
from src.archive import ClassBudgetWrapper, MutationOutcome
from src.search import _violations, run_nsga2
from src.hashing import canonical_hash
from src.selection.constrained_selection import constrained_tournament_select
from src.selection.constrained_environmental import constrained_environmental_selection
from src.representation import from_index, make_rngs, to_index
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def test_constrained_environmental_selection_prefers_feasible_then_crowding():
    objectives = np.asarray([[9, 9], [0, 0], [1, 8], [8, 1]], dtype=float)
    violations = np.asarray([0.2, 0.0, 0.0, 0.0])
    selected, ranks, _ = constrained_environmental_selection(objectives, violations, 2)
    assert selected.tolist() == [1, 2]
    assert ranks.tolist() == [2, 0, 1, 1]


def test_constrained_environmental_fills_remaining_slots_by_violation():
    objectives = np.asarray([[0, 0], [10, 10], [20, 20]], dtype=float)
    violations = np.asarray([2.0, 1.0, 0.0])
    selected, ranks, _ = constrained_environmental_selection(objectives, violations, 2)
    assert selected.tolist() == [2, 1]
    assert ranks.tolist() == [2, 1, 0]


def test_hashoff_cdp_off_matches_phase2_trajectory_and_random_streams():
    config = {
        "seed": 5, "variant": "main", "mu": 12, "lam": 10,
        "max_generations": 3, "max_unique": 70, "max_proposals": 500,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": True, "cache_enabled": True,
        "hash_dedup": False, "class_wrapper": False, "cdp_enabled": False,
        "latency_cap": 0.001,
    }
    rng_old, rng_new = make_rngs(5), make_rngs(5)
    log_old, log_new = ListLogger(), ListLogger()
    old = run_nsga2(config, CountingEvaluator(), rng_old, log_old)
    new = run_nsga2(config, CountingEvaluator(), rng_new, log_new)
    old_populations = [r["population"] for r in log_old.records
                       if r.get("generation", 0) > 0]
    new_populations = [r["population"] for r in log_new.records
                       if r.get("generation", 0) > 0]
    assert old_populations == new_populations
    assert old["history"] == new["history"]
    assert old["total_proposals"] == new["total_proposals"]
    assert all(not row.get("cdp_enabled", False) for row in log_new.records)
    assert all(
        not any(row.get("population_violations", []))
        for row in log_new.records if "population_violations" in row
    )
    for name in ("init", "variation", "selection", "repair"):
        assert getattr(rng_old, name).bit_generator.state == getattr(rng_new, name).bit_generator.state


def test_cdp_parent_indices_match_the_public_batch_helper_rng_sequence():
    ranks = np.asarray([0, 1, 1, 2], dtype=np.int64)
    crowding = np.asarray([0.0, 2.0, 1.0, np.inf])
    rng_loop, rng_helper = np.random.default_rng(927), np.random.default_rng(927)
    actual = search_module._parent_indices(ranks, crowding, 40, rng_loop)

    expected = np.empty(40, dtype=np.int64)
    for i in range(len(expected)):
        pair = rng_helper.choice(len(ranks), size=2, replace=False)
        expected[i] = constrained_tournament_select(pair, ranks, crowding, rng_helper)
    np.testing.assert_array_equal(actual, expected)
    assert rng_loop.bit_generator.state == rng_helper.bit_generator.state


@pytest.mark.parametrize("seed", range(30))
def test_hash_dedup_and_mock_latency_cdp_respect_budget(seed, monkeypatch):
    config = {
        "seed": seed, "variant": "main", "mu": 10, "lam": 8,
        "max_generations": 3, "max_unique": 30, "max_proposals": 200,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": True, "cache_enabled": True,
        "hash_dedup": True, "class_wrapper": True,
        "cdp_enabled": True, "latency_cap": 12.0,
    }
    mutation_events = []
    original_mutate_active_edge = search_module.mutate_active_edge

    def tracked_mutate_active_edge(*args, **kwargs):
        outcome = original_mutate_active_edge(*args, **kwargs)
        mutation_events.append((tuple(args[0]), outcome.arch, outcome.attempts, outcome.failed))
        return outcome

    monkeypatch.setattr(search_module, "mutate_active_edge", tracked_mutate_active_edge)

    def run_once():
        mutation_start = len(mutation_events)
        base = CountingEvaluator()
        wrapper = ClassBudgetWrapper(base, 30, mode="class", max_raw_proposals=200)
        logger = ListLogger()
        rngs = make_rngs(seed)
        callback_calls = []

        def latency_fn(arch):
            callback_calls.append(tuple(arch))
            return float(sum(arch))

        result = run_nsga2(config, wrapper, rngs, logger, latency_fn=latency_fn)
        wrapper.check_identities()
        return base, wrapper, logger, rngs, callback_calls, result, mutation_events[mutation_start:]

    base_a, wrapper_a, logger_a, rngs_a, calls_a, result_a, mutations_a = run_once()
    base_b, wrapper_b, logger_b, rngs_b, calls_b, result_b, mutations_b = run_once()

    assert result_a["achieved_unique"] == result_b["achieved_unique"] == 30
    assert result_a == result_b
    assert logger_a.records == logger_b.records
    assert calls_a == calls_b
    assert mutations_a == mutations_b and mutations_a
    assert wrapper_a.entries == wrapper_b.entries
    assert wrapper_a.n_unique() == wrapper_a.n_calls() == 30
    assert result_a["archive"]["unique_evaluations"] == wrapper_a.n_unique()
    assert all(row["cdp_enabled"] for row in logger_a.records if "generation" in row)
    assert result_a["n_infeasible"] == result_a["n_repaired"] + result_a["n_repair_failed"]
    assert result_a["n_repair_failed"] == 0
    if seed == 0:
        assert result_a["n_repaired"] > 0
    assert result_a["n_duplicates"] >= 0
    class_keys = [canonical_hash(entry.architecture) for entry in wrapper_a.entries]
    assert len(class_keys) == len(set(class_keys)) == wrapper_a.n_unique()
    assert base_a.n_unique() == base_b.n_unique() == wrapper_a.n_unique()
    for name in ("init", "variation", "selection", "repair"):
        assert getattr(rngs_a, name).bit_generator.state == getattr(rngs_b, name).bit_generator.state

    for record in logger_a.records:
        if "population" not in record:
            continue
        indices = record["population"]
        objectives = record["population_F"]
        violations = record["population_violations"]
        assert len(indices) == len(objectives) == len(violations) == config["mu"]
        for index, objective, violation in zip(indices, objectives, violations):
            arch = from_index(index)
            expected_objective = [
                (index * 7919 % 15625) / 15625.0,
                (index * 104729 % 15625) / 15625.0,
            ]
            assert objective == expected_objective
            assert violation == max(0.0, float(sum(arch)) - config["latency_cap"])


@pytest.mark.parametrize("latency_a,latency_b", [(20.0, 0.0), (12.0, 11.0)])
def test_phase3_parent_selection_prefers_feasibility_then_lower_violation(
    monkeypatch, latency_a, latency_b
):
    arch_a, arch_b = (1, 1, 1, 1, 1, 1), (2, 2, 2, 2, 2, 2)
    config = {
        "seed": 2, "variant": "mutation_off", "mu": 2, "lam": 2,
        "max_generations": 1, "max_unique": 10, "max_proposals": 4,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": False,
        "repair_enabled": False, "cache_enabled": True,
        "hash_dedup": False, "class_wrapper": False,
        "cdp_enabled": True, "latency_cap": 10.0,
    }
    monkeypatch.setattr(
        search_module,
        "initial_population_classes",
        lambda _rng, _n, *, hash_dedup: np.asarray([arch_a, arch_b], dtype=np.int64),
    )

    class TradeoffEvaluator(CountingEvaluator):
        def evaluate(self, arch):
            super().evaluate(arch)
            return (0.0, 0.0) if sum(arch) == sum(arch_a) else (1.0, 1.0)

    crossed = []

    def crossover(left, right, _rng, *, pc):
        crossed.append((tuple(left), tuple(right)))
        return [tuple(left), tuple(right)]

    monkeypatch.setattr(search_module, "crossover", crossover)
    latencies = {sum(arch_a): latency_a, sum(arch_b): latency_b}
    callback_calls = []

    def latency_fn(arch):
        callback_calls.append(tuple(arch))
        return latencies[sum(arch)]

    logger = ListLogger()
    result = run_nsga2(config, TradeoffEvaluator(), make_rngs(2), logger, latency_fn=latency_fn)
    assert crossed and all(pair == (arch_b, arch_b) for pair in crossed)
    assert callback_calls[:2] == [arch_a, arch_b]

    final_generation = next(record for record in logger.records if record.get("generation") == 1)
    assert final_generation["population"] == [to_index(arch_b), to_index(arch_a)]
    assert final_generation["population_F"] == [[1.0, 1.0], [0.0, 0.0]]
    assert final_generation["population_violations"] == [
        max(0.0, latency_b - 10.0), max(0.0, latency_a - 10.0)
    ]
    assert result["n_duplicates"] == 2


def test_phase3_duplicate_children_do_not_enter_archive_twice(monkeypatch):
    config = {
        "seed": 4, "variant": "mutation_off", "mu": 4, "lam": 4,
        "max_generations": 1, "max_unique": 20, "max_proposals": 8,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": False,
        "repair_enabled": False, "cache_enabled": True,
        "hash_dedup": True, "class_wrapper": True, "cdp_enabled": False,
    }

    def duplicate_crossover(left, right, _rng, *, pc):
        return [tuple(left), tuple(right)]

    monkeypatch.setattr(search_module, "crossover", duplicate_crossover)
    wrapper = ClassBudgetWrapper(CountingEvaluator(), 20, mode="class", max_raw_proposals=8)
    result = run_nsga2(config, wrapper, make_rngs(4), ListLogger())
    wrapper.check_identities()
    assert result["n_duplicates"] == 4
    assert wrapper.counters()["repeated_proposals"] == 4
    assert wrapper.n_unique() == wrapper.n_calls() == config["mu"]
    class_keys = [canonical_hash(entry.architecture) for entry in wrapper.entries]
    assert len(class_keys) == len(set(class_keys)) == config["mu"]


def test_phase3_rejects_failed_repair_without_evaluating_child(monkeypatch):
    config = {
        "seed": 8, "variant": "main", "mu": 2, "lam": 2,
        "max_generations": 1, "max_unique": 10, "max_proposals": 4,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": True, "cache_enabled": True,
        "hash_dedup": True, "class_wrapper": True,
        "cdp_enabled": True, "latency_cap": 0.0,
    }
    connected = np.asarray([(1, 1, 1, 1, 1, 1), (2, 2, 2, 2, 2, 2)], dtype=np.int64)
    disconnected = (1, 0, 0, 0, 0, 0)
    monkeypatch.setattr(
        search_module,
        "initial_population_classes",
        lambda _rng, _n, *, hash_dedup: connected.copy(),
    )
    monkeypatch.setattr(
        search_module,
        "mutate_active_edge",
        lambda *_args, **_kwargs: MutationOutcome(disconnected, 1, False, False),
    )
    original_process_proposal = search_module.process_proposal

    def fail_repair(arch, evaluator, counters, **kwargs):
        return original_process_proposal(
            arch, evaluator, counters, repair_fn=lambda candidate, _rng: candidate, **kwargs
        )

    monkeypatch.setattr(search_module, "process_proposal", fail_repair)
    base = CountingEvaluator()
    wrapper = ClassBudgetWrapper(base, 10, mode="class", max_raw_proposals=4)
    result = run_nsga2(
        config, wrapper, make_rngs(8), ListLogger(), latency_fn=lambda arch: float(sum(arch))
    )
    wrapper.check_identities()
    assert result["n_infeasible"] == result["n_repair_failed"] == 2
    assert result["n_repaired"] == 0
    assert result["n_calls"] == result["achieved_unique"] == wrapper.n_unique() == 2
    assert len(wrapper.entries) == 2
    assert disconnected not in base.evaluated


def test_cdp_off_rejects_but_never_invokes_latency_callback():
    config = {
        "seed": 1, "variant": "main", "mu": 4, "lam": 2,
        "max_generations": 0, "max_unique": 10, "max_proposals": 20,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": False, "cache_enabled": True,
        "hash_dedup": False, "class_wrapper": False, "cdp_enabled": False,
    }
    calls = []

    def latency_fn(_arch):
        calls.append(True)
        return 0.0

    with pytest.raises(ValueError, match="only used when cdp_enabled is true"):
        run_nsga2(config, CountingEvaluator(), make_rngs(1), ListLogger(), latency_fn=latency_fn)
    assert calls == []


def test_violation_callback_calculates_cap_excess_and_validates_measurements():
    population = np.asarray([(1, 1, 1, 1, 1, 1), (2, 2, 2, 2, 2, 2)], dtype=np.int64)
    np.testing.assert_array_equal(
        _violations(population, lambda arch: float(sum(arch)), 10.0), [0.0, 2.0]
    )
    for invalid_latency in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="latency_fn must return finite"):
            _violations(population[:1], lambda _arch, value=invalid_latency: value, 10.0)


def test_cdp_requires_latency_callback_and_valid_cap():
    config = {
        "seed": 1, "variant": "main", "mu": 2, "lam": 2,
        "max_generations": 0, "max_unique": 10, "max_proposals": 20,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": False, "cache_enabled": True,
        "hash_dedup": False, "class_wrapper": False, "cdp_enabled": True,
        "latency_cap": 10.0,
    }
    with pytest.raises(ValueError, match="requires latency_fn"):
        run_nsga2(config, CountingEvaluator(), make_rngs(1), ListLogger())
    for invalid_cap in (None, -1.0, np.nan, np.inf, True):
        invalid_config = {**config, "latency_cap": invalid_cap}
        with pytest.raises(ValueError, match="finite non-negative latency_cap"):
            run_nsga2(
                invalid_config, CountingEvaluator(), make_rngs(1), ListLogger(),
                latency_fn=lambda _arch: 0.0,
            )
