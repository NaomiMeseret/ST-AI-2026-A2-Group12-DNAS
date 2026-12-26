import json
from pathlib import Path

import numpy as np

from experiments.hash_comparison import analyze as analysis_module
from experiments.hash_comparison import run as runner
from src.archive import ClassBudgetWrapper, initial_population_classes
from src.hashing import canonical_hash
from src.representation import from_index, make_rngs, population_to_indices
from src.search import run_nsga2
from tests.helpers import ListLogger


class TinyEvaluator:
    def __init__(self):
        self.calls = 0

    def evaluate(self, arch):
        self.calls += 1
        values = np.asarray(arch, dtype=float)
        return float(values.mean() / 4), float(values.sum() + 1)

    def n_trials(self, arch):
        return 1


def _alias_pair():
    by_class = {}
    for index in range(15_625):
        arch = from_index(index)
        key = canonical_hash(arch)
        if key in by_class and by_class[key] != arch:
            return by_class[key], arch
        by_class[key] = arch
    raise AssertionError("no equivalent encoding pair found")


def test_wrapper_separates_encoding_duplicates_from_class_equivalences():
    first, alias = _alias_pair()
    off_base = TinyEvaluator()
    off = ClassBudgetWrapper(off_base, 10, mode="encoding")
    off.request(first); off.request(alias); off.request(first)
    off_counts = off.counters()
    assert off_counts["encoding_duplicates"] == 1
    assert off_counts["canonical_equivalence_detections"] == 1
    assert off_counts["unique_evaluations"] == 2
    assert off_counts["unique_graph_evaluations"] == 1
    assert off_counts["benchmark_calls"] == 2

    on_base = TinyEvaluator()
    on = ClassBudgetWrapper(on_base, 10, mode="class")
    on.request(first); on.request(alias); on.request(first)
    on_counts = on.counters()
    assert on_counts["encoding_duplicates"] == 1
    assert on_counts["canonical_equivalence_detections"] == 1
    assert on_counts["cache_hits"] == 2
    assert on_counts["unique_evaluations"] == on_counts["unique_graph_evaluations"] == 1
    assert on_counts["benchmark_calls"] == 1
    off.check_identities(); on.check_identities()


def test_both_search_arms_use_same_initial_rows_and_standard_mutator(monkeypatch):
    population = initial_population_classes(make_rngs(8).init, 6, hash_dedup=True)
    calls = []
    import src.search as search_module
    standard_mutate = search_module.mutate

    def tracked_mutate(arch, rng, **kwargs):
        calls.append((tuple(arch), kwargs.get("pm"), kwargs.get("enabled")))
        return standard_mutate(arch, rng, **kwargs)

    monkeypatch.setattr(search_module, "mutate", tracked_mutate)
    outputs = []
    for hash_on in (False, True):
        cfg = {
            "seed": 8, "variant": "main", "mu": 6, "lam": 6,
            "max_generations": 1, "max_unique": 18, "max_proposals": 250,
            "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
            "mutation_operator": "standard", "retain_proposal_encoding": True,
            "repair_enabled": True, "cache_enabled": True,
            "hash_dedup": hash_on, "class_wrapper": True,
        }
        wrapper = ClassBudgetWrapper(TinyEvaluator(), 18,
                                     mode="class" if hash_on else "encoding",
                                     max_raw_proposals=250)
        logger = ListLogger()
        result = run_nsga2(cfg, wrapper, make_rngs(8), logger,
                           initial_population_override=population)
        header = next(row for row in logger.records if "initial_population" in row)
        outputs.append((header, result))
        assert header["mutation_operator"] == "standard"
    assert outputs[0][0]["initial_population"] == outputs[1][0]["initial_population"]
    assert calls and all(pm == 1 / 6 and enabled for _, pm, enabled in calls)
    assert outputs[0][1]["achieved_unique"] <= 18
    assert outputs[1][1]["achieved_unique"] <= 18


def test_shared_population_is_persisted_and_corruption_is_rejected(tmp_path):
    first = runner.ensure_initial_population(tmp_path, 3, 40)
    again = runner.ensure_initial_population(tmp_path, 3, 40)
    np.testing.assert_array_equal(first, again)
    path = tmp_path / "initial_populations" / "seed_03.json"
    payload = json.loads(path.read_text())
    payload["encodings"][0][0] = (payload["encodings"][0][0] + 1) % 5
    path.write_text(json.dumps(payload))
    try:
        runner.ensure_initial_population(tmp_path, 3, 40)
    except ValueError as exc:
        assert "checksum mismatch" in str(exc) or "does not match deterministic seed" in str(exc)
    else:
        raise AssertionError("altered shared initial population was accepted")


def test_experiment_configs_differ_only_by_hash_dedup():
    off, on = runner.load_config("hash_off"), runner.load_config("hash_on")
    assert off["hash_dedup"] is False and on["hash_dedup"] is True
    assert {**off, "hash_dedup": None} == {**on, "hash_dedup": None}
    assert off["seeds"] == on["seeds"] == list(range(30))


def test_run_saves_sidecar_and_does_not_overwrite_completed_run(tmp_path, monkeypatch):
    import src.benchmark as benchmark_module
    import src.search as search_module
    from src.representation import to_index

    population = initial_population_classes(make_rngs(1).init, 4, hash_dedup=True)
    config = runner.load_config("hash_off")
    config.update(mu=4, lam=4, max_unique=6, max_proposals=50, seeds=[1])

    class FakeEvaluator(TinyEvaluator):
        def __init__(self, **_kwargs):
            super().__init__()

    monkeypatch.setattr(benchmark_module, "Evaluator", FakeEvaluator)

    def fake_search(run_config, wrapper, _rngs, logger, *, initial_population_override):
        assert np.array_equal(initial_population_override, population)
        arches = [tuple(row) for row in population]
        candidate_index = 0
        while len(arches) < 6:
            candidate = from_index(candidate_index)
            candidate_index += 1
            if candidate not in arches:
                arches.append(candidate)
        values = [wrapper.evaluate(arch) for arch in arches]
        history = {"index": [to_index(arch) for arch in arches],
                   "f1": [value[0] for value in values],
                   "f2": [value[1] for value in values]}
        logger.log({"seed": 1, "config": run_config, "mutation_operator": "standard",
                    "initial_population": population_to_indices(population).tolist()})
        logger.log({"seed": 1, "history": history, "archive": wrapper.counters(),
                    "stopped_by": "max_unique", "achieved_unique": 6})
        return {"history": history, "stopped_by": "max_unique", "achieved_unique": 6}

    monkeypatch.setattr(search_module, "run_nsga2", fake_search)
    assert runner._run_one("hash_off", config, 1, population, object(), tmp_path) == "complete"
    log = tmp_path / "hash_off/run_logs/seed_01.jsonl"
    sidecar = tmp_path / "hash_off/run_logs/seed_01.evals.jsonl"
    assert log.is_file() and sidecar.is_file()
    before = log.read_bytes()
    assert len(sidecar.read_text().splitlines()) == 6
    assert runner._run_one("hash_off", config, 1, population, None, tmp_path) == "complete"
    assert log.read_bytes() == before

    partial_root = tmp_path / "partial"
    partial = partial_root / "hash_off/run_logs/seed_02.jsonl.part"
    partial.parent.mkdir(parents=True)
    partial.write_text("partial")
    try:
        runner._run_one("hash_off", config, 2, population, object(), partial_root)
    except FileExistsError as exc:
        assert "preserving" in str(exc)
    else:
        raise AssertionError("partial run output should be preserved and rejected")


def test_analyzer_reports_all_missing_runs_without_claiming_pairs(tmp_path):
    exact_path = tmp_path / "exact.json"
    exact_path.write_text(json.dumps({
        "normalization_bounds": {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 10},
        "exact_front": [{"f1": 0.1, "f2": 2.0}],
    }))
    output_root = tmp_path / "out"
    output_root.mkdir()
    (output_root / "experiment_config.json").write_text(json.dumps({
        "dataset": "cifar10-valid", "hp": "12",
        "benchmark_file": "data/NAS-Bench-201-v1_1-096897.pth",
        "arms": {name: runner.load_config(name) for name in ("hash_off", "hash_on")},
    }))
    report = analysis_module.analyze(output_root, exact_path)
    assert report["matched_pair_count"] == 0
    assert not report["all_60_complete"]
    assert len((output_root / "run_results.csv").read_text().splitlines()) == 61
    summary = (output_root / "summary.csv").read_text()
    assert "missing" in summary


def test_analyzer_computes_paired_metrics_and_holm_for_complete_matches(tmp_path, monkeypatch):
    import csv

    root = tmp_path / "results"
    root.mkdir()
    seeds = (0, 1, 2)
    monkeypatch.setattr(analysis_module, "SEEDS", seeds)
    arms = {name: {**runner.load_config(name), "seeds": list(seeds)}
            for name in ("hash_off", "hash_on")}
    (root / "experiment_config.json").write_text(json.dumps({
        "dataset": "cifar10-valid", "hp": "12",
        "benchmark_file": "data/NAS-Bench-201-v1_1-096897.pth", "arms": arms,
    }))
    exact_path = tmp_path / "exact.json"
    exact_path.write_text(json.dumps({
        "normalization_bounds": {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 10},
        "exact_front": [{"f1": 0.1, "f2": 2.0}],
    }))
    for variant, arm in arms.items():
        for seed in seeds:
            population = runner.ensure_initial_population(root, seed, 40)
            run_dir = root / variant / "run_logs"
            run_dir.mkdir(parents=True, exist_ok=True)
            path = run_dir / f"seed_{seed:02d}.jsonl"
            run_config = {key: value for key, value in arm.items()
                          if key != "seeds"}
            run_config["seed"] = seed
            header = {"seed": seed, "config": run_config, "mutation_operator": "standard",
                      "initial_population": population_to_indices(population).tolist()}
            counter_values = {key: 0 for key in analysis_module.COUNTERS}
            counter_values.update({"unique_evaluations": 1000,
                                   "unique_graph_evaluations": 900 if variant == "hash_off" else 1000,
                                   "benchmark_calls": 1000, "raw_proposals": 1100})
            initial = population_to_indices(population).tolist()
            indices = initial + [i for i in range(15_625) if i not in set(initial)][:960]
            f1 = [0.3 + seed * 0.01 + (0.02 if variant == "hash_on" else 0.0)] * 1000
            f2 = [4.0 + seed] * 1000
            final = {"seed": seed, "history": {"index": indices, "f1": f1, "f2": f2},
                     "archive": counter_values, "stopped_by": "max_unique",
                     "achieved_unique": 1000, "n_calls": 1000}
            summary = {"hash_comparison_run_summary": True, "seed": seed,
                       "runtime_seconds": 5.0 + seed}
            path.write_text("\n".join(json.dumps(row) for row in (header, final, summary)) + "\n")
            sidecar = run_dir / f"seed_{seed:02d}.evals.jsonl"
            sidecar.write_text("\n".join(json.dumps({"index": index, "encoding": list(from_index(index)),
                                                   "f1": a, "f2": b})
                                          for index, a, b in zip(indices, f1, f2)) + "\n")

    report = analysis_module.analyze(root, exact_path)
    assert report["matched_pair_count"] == 3
    assert len(report["paired_tests"]) == 9
    assert all(row["n_pairs"] == 3 for row in report["paired_tests"])
    assert all(row["holm_adjusted_p_value"] is not None for row in report["paired_tests"])
    with (root / "run_results.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 6
    assert (root / "summary.csv").is_file()
    assert (root / "metrics.json").is_file()

    (root / "hash_on/run_logs/seed_02.jsonl").unlink()
    partial_report = analysis_module.analyze(root, exact_path)
    assert partial_report["matched_pair_count"] == 2
    assert not partial_report["all_60_complete"]
