import json
import sys

import experiments.run_method as method_runner
import experiments.run_nsga2 as nsga_runner
from src.representation import from_index
from src.representation import to_index
from tests.fakes import CountingEvaluator


class RunnerEvaluator(CountingEvaluator):
    def __init__(self, api=None, dataset="cifar10-valid", cache_enabled=True):
        super().__init__(cache_enabled=cache_enabled)
        self.api = api
        self.dataset = dataset


def _assert_sidecar(path, expected_count):
    assert path.is_file()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == expected_count
    for row in rows:
        assert set(row) == {"index", "encoding", "f1", "f2"}
        assert row["encoding"] == list(from_index(row["index"]))


def test_nsga2_runner_writes_sidecar_at_seed_filename_and_output_directory(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "nsga.json"
    out_dir = tmp_path / "nsga-results"
    config_path.write_text(json.dumps({
        "variant": "main", "mu": 4, "lam": 4, "max_generations": 0,
        "max_unique": 4, "max_proposals": 8, "pc": 0.9, "pm": 1 / 6,
        "mutation_enabled": True, "genotype_aware_selection": False,
        "repair_enabled": False, "cache_enabled": True,
        "seeds": [7], "output_dir": str(out_dir),
    }))
    monkeypatch.setattr(nsga_runner, "NASBench201API", lambda *a, **k: object())
    monkeypatch.setattr(nsga_runner, "Evaluator", RunnerEvaluator)
    monkeypatch.setattr(sys, "argv", ["run_nsga2", "--config", str(config_path)])

    nsga_runner.main()

    assert (out_dir / "seed_07.jsonl").is_file()
    _assert_sidecar(out_dir / "seed_07.evals.jsonl", 4)


def test_generic_method_runner_writes_sidecar_in_dataset_config_directory(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "random_search.json"
    config_path.write_text(json.dumps({
        "variant": "random_search", "dataset": "cifar10", "seeds": [9],
        "output_dir": str(tmp_path / "unused"), "mu": 4, "max_unique": 4,
        "max_proposals": 8, "pm": 1 / 6, "repair_enabled": False,
        "cache_enabled": True,
    }))
    monkeypatch.setattr(method_runner, "NASBench201API", lambda *a, **k: object())
    monkeypatch.setattr(method_runner, "Evaluator", RunnerEvaluator)
    monkeypatch.setattr(sys, "argv", [
        "run_method", "--config", str(config_path), "--out", str(tmp_path / "methods")
    ])

    method_runner.main()

    output = tmp_path / "methods" / "cifar10" / "random_search"
    assert (output / "seed_09.jsonl").is_file()
    _assert_sidecar(output / "seed_09.evals.jsonl", 4)


def test_nsga2_runner_recovers_missing_sidecar_without_loading_benchmark_or_rewriting_run(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "nsga-existing.json"
    out_dir = tmp_path / "existing-results"
    out_dir.mkdir()
    config_path.write_text(json.dumps({
        "variant": "main", "mu": 4, "lam": 4, "max_generations": 0,
        "max_unique": 4, "max_proposals": 8, "pc": 0.9, "pm": 1 / 6,
        "mutation_enabled": True, "genotype_aware_selection": False,
        "repair_enabled": False, "cache_enabled": True,
        "seeds": [5], "output_dir": str(out_dir),
    }))
    arch_index = to_index((0, 1, 2, 3, 4, 0))
    run_path = out_dir / "seed_05.jsonl"
    original = json.dumps({"n_calls": 1, "history": {
        "index": [arch_index], "f1": [0.2], "f2": [10.0]
    }}) + "\n"
    run_path.write_text(original)
    monkeypatch.setattr(nsga_runner, "NASBench201API", lambda *a, **k: (_ for _ in ()).throw(AssertionError("API loaded")))
    monkeypatch.setattr(sys, "argv", ["run_nsga2", "--config", str(config_path)])

    nsga_runner.main()

    assert run_path.read_text() == original
    sidecar = out_dir / "seed_05.evals.jsonl"
    _assert_sidecar(sidecar, 1)
    row = json.loads(sidecar.read_text().strip())
    assert row == {"index": arch_index, "encoding": [0, 1, 2, 3, 4, 0], "f1": 0.2, "f2": 10.0}


def test_generic_runner_recovers_missing_sidecar_without_loading_benchmark_or_rewriting_run(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "existing-rs.json"
    config_path.write_text(json.dumps({
        "variant": "random_search", "dataset": "cifar10", "seeds": [6],
        "output_dir": str(tmp_path / "unused"), "mu": 4, "max_unique": 4,
        "max_proposals": 8, "pm": 1 / 6, "repair_enabled": False,
        "cache_enabled": True,
    }))
    output = tmp_path / "recovered" / "cifar10" / "existing-rs"
    output.mkdir(parents=True)
    arch_index = to_index((4, 3, 2, 1, 0, 4))
    run_path = output / "seed_06.jsonl"
    original = json.dumps({"n_calls": 1, "history": {
        "index": [arch_index], "f1": [0.3], "f2": [9.0]
    }}) + "\n"
    run_path.write_text(original)
    monkeypatch.setattr(method_runner, "NASBench201API", lambda *a, **k: (_ for _ in ()).throw(AssertionError("API loaded")))
    monkeypatch.setattr(sys, "argv", [
        "run_method", "--config", str(config_path), "--out", str(tmp_path / "recovered")
    ])

    method_runner.main()

    assert run_path.read_text() == original
    sidecar = output / "seed_06.evals.jsonl"
    _assert_sidecar(sidecar, 1)
    row = json.loads(sidecar.read_text().strip())
    assert row == {"index": arch_index, "encoding": [4, 3, 2, 1, 0, 4], "f1": 0.3, "f2": 9.0}
