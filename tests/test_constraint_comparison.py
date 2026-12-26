import copy
import json
import sys

import numpy as np
import pytest

import src.search as search_module
import experiments.run_constraint_comparison as runner
from analysis.constraint_comparison import paired_comparisons, score
from experiments.prepare_constraint_comparison import STRICT_CONFIG_NAMES, configurations
from experiments.run_constraint_comparison import validate_config
from src.benchmark.architecture import arch_to_benchmark_string
from src.benchmark.hw_latency import HWLatency, SPACE_SIZE
from src.representation import from_index, make_rngs, to_index
from src.search import run_nsga2
from src.selection.constrained_selection import constrained_dominates
from src.selection.static_penalty import WEIGHTS, penalized_objectives
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


@pytest.fixture(scope="module")
def hardware_data():
    configs = [{"arch_str": arch_to_benchmark_string(from_index(i))}
               for i in reversed(range(SPACE_SIZE))]
    return {"nasbench201": {"cifar10": {
        "config": configs, "edgegpu_latency": np.arange(1, SPACE_SIZE + 1, dtype=float)
    }}}


def test_hardware_mapping_cache_and_missing(hardware_data):
    provider = HWLatency(dataset="cifar10-valid", device="edgegpu", data=hardware_data)
    assert provider(from_index(0)) == SPACE_SIZE
    assert provider(from_index(SPACE_SIZE - 1)) == 1
    assert provider(from_index(0)) == SPACE_SIZE
    assert len(provider._cache) == 2
    assert provider.metadata()["unit"] == "ms"
    with pytest.raises(ValueError, match="Missing"):
        HWLatency(dataset="cifar100", device="edgegpu", data=hardware_data)
    bad = copy.deepcopy(hardware_data)
    bad["nasbench201"]["cifar10"]["edgegpu_latency"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        HWLatency(dataset="cifar10", device="edgegpu", data=bad)


@pytest.mark.parametrize("weight", WEIGHTS)
def test_penalty_formula_and_unchanged_input(weight):
    f = np.array([[0.2, 10], [0.3, 20], [0.4, 30]])
    before = f.copy()
    result = penalized_objectives(f, [0, 2, 4], 10, weight)
    np.testing.assert_allclose(result, f + np.array([0, 0.2, 0.4])[:, None] * weight)
    np.testing.assert_array_equal(f, before)


@pytest.mark.parametrize("cap", [0, -1, np.nan, np.inf, None, True])
def test_invalid_cap(cap):
    with pytest.raises(ValueError):
        penalized_objectives([[1, 2]], [0], cap, 1)


def test_cdp_rules():
    assert constrained_dominates([9, 9], 0, [0, 0], 1)
    assert constrained_dominates([1, 2], 0, [2, 2], 0)
    assert constrained_dominates([9, 9], 1, [0, 0], 2)
    assert not constrained_dominates([0, 0], 1, [9, 9], 1)


@pytest.mark.parametrize("latency", [None, np.nan, np.inf, -1])
def test_missing_or_invalid_latency_is_not_zero(latency):
    with pytest.raises(ValueError, match="latency_fn"):
        search_module._violations(np.array([from_index(0)]), lambda _: latency, 2)


def test_config_parity():
    audit = {"sha256": "test", "datasets": {"cifar10-valid": {
        "limits": {"strict": 1.0, "relaxed": 2.0}}}}
    configs = configurations(audit)
    assert len(configs) == 10
    for cfg in configs.values():
        validate_config(cfg, audit)
        assert cfg["seeds"] == list(range(30))
        assert cfg["max_unique"] == 1000
    altered = dict(next(iter(configs.values())), pm=0.123)
    with pytest.raises(ValueError):
        validate_config(altered, audit)


def test_strict_batch_validates_only_five_matched_configs(tmp_path):
    audit = {"sha256": "test", "datasets": {"cifar10-valid": {
        "limits": {"strict": 1.0, "relaxed": 2.0}}}}
    for name, config in configurations(audit).items():
        (tmp_path / name).write_text(json.dumps(config))
    selected = runner.strict_configurations(audit, tmp_path)
    assert len(selected) == 5
    assert sum(len(c["seeds"]) for c in selected) == 150
    assert all(c["latency_level"] == "strict" and c["max_unique"] == 1000 for c in selected)
    assert [c.get("penalty_weight") for c in selected] == [None, 0.1, 1, 10, 100]
    (tmp_path / STRICT_CONFIG_NAMES[0]).write_text(
        (tmp_path / "relaxed_cdp.json").read_text()
    )
    with pytest.raises(ValueError):
        runner.strict_configurations(audit, tmp_path)


def test_batch_cli_requires_run_and_confirmation(monkeypatch):
    audit = {"sha256": "test", "datasets": {"cifar10-valid": {
        "limits": {"strict": 1.0, "relaxed": 2.0}}}}
    configs = [configurations(audit)[name] for name in STRICT_CONFIG_NAMES]
    monkeypatch.setattr(runner, "prepare", lambda _: audit)
    monkeypatch.setattr(runner, "strict_configurations", lambda _: configs)
    monkeypatch.setattr(runner, "fingerprint", lambda _: "benchmark")
    calls = []

    def fake_batch(configs, benchmark, hw_path, digest):
        calls.extend(configs)

    monkeypatch.setattr(runner, "run_batch", fake_batch)
    monkeypatch.setattr(sys, "argv", ["runner", "--strict-batch"])
    runner.main()
    assert not calls
    monkeypatch.setattr(sys, "argv", ["runner", "--strict-batch", "--run"])
    with pytest.raises(SystemExit):
        runner.main()
    assert not calls
    monkeypatch.setattr(sys, "argv", ["runner", "--strict-batch", "--run", "--confirm-proposed-policy"])
    runner.main()
    assert calls == configs


def test_relaxed_execution_is_rejected():
    with pytest.raises(ValueError, match="excluded"):
        runner.run({"latency_level": "relaxed"}, "unused", "unused")


@pytest.mark.parametrize("method,weight", [("cdp", None), *[("static_penalty", w) for w in WEIGHTS]])
def test_small_search_preserves_objectives_and_records_constraints(method, weight):
    cfg = dict(seed=0, variant="main", mu=6, lam=4, max_generations=4,
               max_unique=12, max_proposals=300, pc=0.9, pm=1/6,
               mutation_enabled=True, repair_enabled=True, cache_enabled=True,
               constraint_method=method, cdp_enabled=method == "cdp", latency_cap=2.0)
    if weight is not None:
        cfg["penalty_weight"] = weight
    logger = ListLogger()
    out = run_nsga2(cfg, CountingEvaluator(), make_rngs(0), logger,
                    latency_fn=lambda arch: float(1 + to_index(arch) % 4))
    records = out["constraint_history"]
    assert len(records) == out["achieved_unique"] == len({r["index"] for r in records})
    for r in records:
        assert r["f1"] == (r["index"] * 7919 % 15625) / 15625.0
        assert r["feasible"] == (r["latency"] <= 2)
        assert r["cv_norm"] == max(0, r["latency"] - 2) / 2
        if weight is not None:
            assert r["f1_pen"] == pytest.approx(r["f1"] + weight * r["cv_norm"])
            assert r["f2_pen"] == pytest.approx(r["f2"] + weight * r["cv_norm"])
    assert logger.records[-1]["constraint_history"] == records


def test_metrics_and_paired_statistics():
    ranges = dict(f1_min=0, f1_max=1, f2_min=0, f2_max=1)
    records = [{"index": 0, "f1": 0.2, "f2": 0.5, "latency": 2,
                "violation": 0, "cv_norm": 0, "feasible": True},
               {"index": 1, "f1": 0, "f2": 0, "latency": 3,
                "violation": 1, "cv_norm": 0.5, "feasible": False}]
    result = score(records, 2, ranges)
    assert result["feasible_hv"] == pytest.approx(0.54)
    assert result["feasibility_rate"] == 0.5
    assert result["mean_cv_norm"] == 0.25
    assert result["igd"] is None
    with pytest.raises(ValueError):
        score([dict(records[0], feasible=False)], 2, ranges)
    rows = [dict(level="strict", method=m, seed=s, **{k: v for k, v in result.items()})
            for m in ("cdp", "penalty_1") for s in range(3)]
    tests = paired_comparisons(rows)
    entry = next(t for t in tests if t["level"] == "strict" and t["metric"] == "feasible_hv"
                 and t["comparison"] == "cdp vs penalty_1")
    assert entry["n_pairs"] == 3 and entry["p_raw"] == entry["p_holm"] == 1


def test_penalized_values_are_used_for_selection(monkeypatch):
    original = search_module._select
    seen = []

    def check(values, violations, mu, constrained, architectures):
        raw = np.array([[(to_index(a) * 7919 % 15625) / 15625.0,
                         (to_index(a) * 104729 % 15625) / 15625.0] for a in architectures])
        np.testing.assert_allclose(values, raw + 10 * np.asarray(violations)[:, None] / 2)
        seen.append(True)
        return original(values, violations, mu, constrained, architectures)

    monkeypatch.setattr(search_module, "_select", check)
    cfg = dict(seed=1, mu=6, lam=4, max_generations=3, max_unique=10,
               max_proposals=300, constraint_method="static_penalty",
               penalty_weight=10, cdp_enabled=False, latency_cap=2.0)
    run_nsga2(cfg, CountingEvaluator(), make_rngs(1), ListLogger(),
              latency_fn=lambda a: float(1 + to_index(a) % 4))
    assert seen


def test_runner_resumes_only_matching_completed_runs(tmp_path, monkeypatch):
    import nas_201_api
    import src.search

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "prepare", lambda _: {})
    monkeypatch.setattr(runner, "validate_config", lambda *_: None)
    monkeypatch.setattr(runner, "git", lambda *args: "revision" if args[0] == "rev-parse" else "")

    class Latency:
        sha256 = "hardware"

        def __init__(self, *args, **kwargs):
            pass

        def metadata(self):
            return {"sha256": self.sha256}

    monkeypatch.setattr(runner, "HWLatency", Latency)
    monkeypatch.setattr(nas_201_api, "NASBench201API", lambda *args, **kwargs: object())
    calls = []

    def fake_run(config, evaluator, rngs, logger, **kwargs):
        calls.append(config["seed"])
        history = {"index": [0], "f1": [0.2], "f2": [10.0]}
        constraints = [{"index": 0, "f1": 0.2, "f2": 10.0, "latency": 1.0,
                        "violation": 0.0, "cv_norm": 0.0, "feasible": True}]
        logger.log({"seed": config["seed"], "config": config})
        logger.log({"achieved_unique": 1, "n_calls": 1, "stopped_by": "max_unique",
                    "history": history, "constraint_history": constraints})
        return {"achieved_unique": 1, "stopped_by": "max_unique", "history": history}

    monkeypatch.setattr(src.search, "run_nsga2", fake_run)
    benchmark = tmp_path / "benchmark.pth"
    benchmark.write_bytes(b"mock")
    config = {"seeds": [0], "max_unique": 1, "output_dir": str(tmp_path / "runs"),
              "latency_sha256": "hardware"}
    runner.run(config, benchmark, "unused")
    runner.run(config, benchmark, "unused")
    assert calls == [0]
    sidecar = tmp_path / "runs" / "seed_00.evals.jsonl"
    original = sidecar.read_text()
    sidecar.write_text('{"index":0}\n')
    with pytest.raises(ValueError, match="Incompatible"):
        runner.run(config, benchmark, "unused")
    sidecar.write_text(original)
    log = tmp_path / "runs" / "seed_00.jsonl"
    original_log = log.read_text()
    log.write_text(original_log + "\n")
    with pytest.raises(ValueError, match="checksum"):
        runner.run(config, benchmark, "unused")
    log.write_text(original_log)
    (tmp_path / "runs" / "seed_00.manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Incompatible"):
        runner.run(config, benchmark, "unused")


def test_interrupted_seed_is_preserved_and_never_skipped(tmp_path, monkeypatch):
    import src.search

    config = {"seeds": [0], "max_unique": 10, "output_dir": str(tmp_path)}
    setup = (lambda _: 1.0, {"config_sha256": "test"})
    events = []

    def interrupted(config, evaluator, rngs, logger, **kwargs):
        logger.log({"generation": 0, "n_unique": 4, "n_proposals": 99})
        raise RuntimeError("interrupted")

    monkeypatch.setattr(src.search, "run_nsga2", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.run(config, "unused", "unused", api=object(), prepared=setup,
                   event=lambda seed, status: events.append((seed, status)))
    part = tmp_path / "seed_00.jsonl.part"
    saved = part.read_text()
    assert events == [(0, "running"), (0, "failed")]
    assert runner.latest_unique(part) == 4
    with pytest.raises(runner.SeedOutputError, match="Unfinished"):
        runner.run(config, "unused", "unused", api=object(), prepared=setup)
    assert part.read_text() == saved
    assert not (tmp_path / "seed_00.jsonl").exists()


def test_batch_summary_reports_failure_and_pending(tmp_path, monkeypatch):
    configs = [{"output_dir": str(tmp_path / "strict" / method), "seeds": [0, 1]}
               for method in ("cdp", "penalty_1")]
    monkeypatch.setattr(runner, "prepare_run", lambda *args: (None, {}))

    def plan(config, provenance, seeds=None):
        skipped = seeds if config["output_dir"].endswith("cdp") and seeds == [0] else []
        return [], skipped

    def fail(config, benchmark, hw_path, *, api, prepared, event):
        event(0, "skipped")
        event(1, "running")
        event(1, "failed")
        raise RuntimeError("test failure")

    monkeypatch.setattr(runner, "plan", plan)
    monkeypatch.setattr(runner, "run", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        runner.run_batch(configs, "unused", "unused", "digest")
    summaries = list((tmp_path / "strict").glob("batch_summary_*.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text())
    assert summary["status"] == "failed"
    assert summary["counts"] == {"completed": 0, "skipped": 1, "failed": 1, "pending": 2, "running": 0}


def test_batch_summary_completes_and_reuses_api(tmp_path, monkeypatch):
    configs = [{"output_dir": str(tmp_path / "strict" / method), "seeds": [0, 1]}
               for method in ("cdp", "penalty_1")]
    monkeypatch.setattr(runner, "prepare_run", lambda *args: (None, {}))
    monkeypatch.setattr(runner, "plan", lambda *args, **kwargs: ([], []))
    api = object()
    seen = []

    def complete(config, benchmark, hw_path, *, api, prepared, event):
        seen.append(api)
        for seed in config["seeds"]:
            event(seed, "running")
            event(seed, "complete")
        return sentinel

    sentinel = api
    monkeypatch.setattr(runner, "run", complete)
    runner.run_batch(configs, "unused", "unused", "digest")
    summary = json.loads(next((tmp_path / "strict").glob("batch_summary_*.json")).read_text())
    assert seen == [None, sentinel]
    assert summary["status"] == "completed" and summary["counts"]["completed"] == 4


def test_status_reads_unique_counts_not_proposals(tmp_path, capsys):
    method = tmp_path / "cdp"
    method.mkdir()
    (method / "seed_00.jsonl.part").write_text(
        '{"generation":0,"n_unique":615,"n_proposals":999}\n{"partial":'
    )
    (tmp_path / "batch_summary_test.json").write_text(json.dumps({
        "seeds": [{"method": "cdp", "seed": 0, "status": "failed"}]
    }))
    runner.show_status(tmp_path)
    output = capsys.readouterr().out
    assert "615/1000" in output and "failed" in output and "not-started" in output
    assert "999/1000" not in output
