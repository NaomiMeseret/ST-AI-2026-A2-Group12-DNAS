import json

import pytest

from experiments.evoxbench import run_experiment
from tests.benchmarks.evoxbench.fakes import FakeC10MOP3


def test_runner_stops_at_unique_budget_and_writes_reproducible_records(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment, "OFFICIAL_FLOPS_UNIT", "verified fake FLOPs")
    config = {
        "benchmark": "evoxbench", "task": "C-10/MOP3", "variant": "test",
        "mu": 4, "lam": 4, "pc": 1.0, "pm": 1.0,
        "mutation_enabled": True, "genotype_aware_selection": False,
        "repair_enabled": False, "cache_enabled": True,
        "max_proposals": 100, "max_unique": 6, "max_generations": 5,
    }
    output = tmp_path / "seed_00.jsonl"
    final = run_experiment.run_seed(config, 0, output, benchmark=FakeC10MOP3(),
                                    flops_divisor=1.0)
    assert final["achieved_unique"] == 6
    assert final["stopped_by"] == "max_unique"
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [record["record_type"] for record in records][0] == "header"
    assert records[-1]["record_type"] == "final"


def test_runner_refuses_unverified_official_flops_units(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment, "OFFICIAL_FLOPS_UNIT", "[verify: raw or millions]")
    config = {"benchmark": "evoxbench", "task": "C-10/MOP3", "mu": 2,
              "lam": 2, "max_unique": 2, "genotype_aware_selection": False,
              "repair_enabled": False, "cache_enabled": True}
    with pytest.raises(RuntimeError, match="verify official FLOPs"):
        run_experiment.run_seed(config, 0, tmp_path / "seed.jsonl",
                                benchmark=FakeC10MOP3(), flops_divisor=1.0)
