"""Encoding-budget component runners, using mock evaluators only."""
import json
from dataclasses import replace
from pathlib import Path
import sys

import pytest

from experiments import run_method, run_nsga2
from src.proposal_components import MOACOProposalComponent, MOPSOProposalComponent
from src.hashing import canonical_hash
from src.representation import make_rngs
from src.search import run_nsga2 as search
import numpy as np
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cifar10", "cifar100", "ImageNet16-120")
APPROVED_PSO = dict(mopso_inertia=0.7, mopso_cognitive=1.5,
                    mopso_social=1.5, mopso_velocity_limit=4.0)


def load_config(component, dataset):
    return json.loads((ROOT / f"configs/{component}/{dataset}/nsga2_{component}.json").read_text())


@pytest.mark.parametrize("component", ["moaco", "mopso"])
@pytest.mark.parametrize("dataset", DATASETS)
def test_templates_match_main_encoding_protocol(component, dataset):
    cfg = load_config(component, dataset)
    full = json.loads((ROOT / f"configs/components/{dataset}/nsga2_full.json").read_text())
    for key in ("seeds", "mu", "lam", "max_generations", "max_unique", "max_proposals",
                "pc", "pm", "mutation_enabled", "genotype_aware_selection", "repair_enabled",
                "cache_enabled", "hash_dedup", "class_wrapper", "dataset"):
        assert cfg[key] == full[key], key
    assert cfg["seeds"] == list(range(30)) and cfg["max_unique"] == 1000
    assert cfg["cache_enabled"] and not cfg["hash_dedup"] and not cfg["class_wrapper"]
    assert cfg["output_dir"].startswith("results/raw_encoding_components/")
    if component == "mopso":
        assert {key: cfg[key] for key in APPROVED_PSO} == APPROVED_PSO
        run_nsga2.validate_component_config(cfg)


@pytest.mark.parametrize("key", APPROVED_PSO)
def test_missing_mopso_parameter_is_rejected(key):
    cfg = load_config("mopso", "cifar10")
    cfg[key] = None
    with pytest.raises(ValueError, match=key):
        run_nsga2.validate_component_config(cfg)


@pytest.mark.parametrize("dataset", DATASETS)
def test_approved_mopso_limit_clips_each_velocity_logit(dataset):
    from src.operators.mopso import clip_velocity, update_velocity

    cfg = load_config("mopso", dataset)
    limit = cfg["mopso_velocity_limit"]
    velocity = np.tile([-100.0, -2.0, 0.0, 2.0, 100.0], (6, 1))
    original = velocity.copy()
    np.testing.assert_array_equal(clip_velocity(velocity, limit),
                                  np.tile([-4.0, -2.0, 0.0, 2.0, 4.0], (6, 1)))
    position = (1, 1, 1, 1, 1, 1)
    updated = update_velocity(position, position, position, velocity,
                              inertia=cfg["mopso_inertia"], cognitive=cfg["mopso_cognitive"],
                              social=cfg["mopso_social"], velocity_limit=limit,
                              rng=np.random.default_rng(0))
    np.testing.assert_allclose(updated, np.clip(cfg["mopso_inertia"] * velocity, -limit, limit))
    np.testing.assert_array_equal(velocity, original)


@pytest.mark.parametrize("entry", [run_nsga2, run_method])
@pytest.mark.parametrize("component,cls", [("moaco", MOACOProposalComponent),
                                           ("mopso", MOPSOProposalComponent)])
def test_runner_activates_component_and_encoding_budget(tmp_path, monkeypatch, entry, component, cls):
    cfg = load_config(component, "cifar100")
    cfg.update(seeds=[3], mu=10, lam=10, max_unique=20, max_generations=5,
               output_dir=str(tmp_path / "out"))
    path = tmp_path / f"nsga2_{component}.json"
    path.write_text(json.dumps(cfg))
    calls = []
    original = cls.propose

    def tracked(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    class MockEvaluator(CountingEvaluator):
        def __init__(self, api=None, dataset="cifar10-valid", cache_enabled=True):
            super().__init__(cache_enabled)
            assert dataset == "cifar100"

    monkeypatch.setattr(cls, "propose", tracked)
    monkeypatch.setattr(entry, "NASBench201API", lambda *a, **k: object())
    monkeypatch.setattr(entry, "Evaluator", MockEvaluator)
    monkeypatch.setattr(sys, "argv", ["runner", "--config", str(path)])
    entry.main()
    records = [json.loads(line) for line in (tmp_path / "out/seed_03.jsonl").read_text().splitlines()]
    assert calls and records[0]["component"] == component
    assert records[0]["hash_dedup"] is records[0]["class_wrapper"] is False
    if component == "moaco":
        assert all(getattr(calls[0], key) == cfg[f"moaco_{key}"]
                   for key in ("alpha", "beta", "rho", "tau_min"))
        assert records[0]["moaco"]["tau0"] == cfg["moaco_tau0"]
        assert records[0]["moaco"]["beta"] == cfg["moaco_beta"]
    else:
        for key in ("inertia", "cognitive", "social", "velocity_limit"):
            assert getattr(calls[0].parameters, key) == cfg[f"mopso_{key}"] == APPROVED_PSO[f"mopso_{key}"]
        assert records[0]["mopso"]["velocity_limit"] == APPROVED_PSO["mopso_velocity_limit"]
    assert records[-1]["achieved_unique"] == records[-1]["n_calls"] == 20
    assert "archive" not in records[-1]
    assert (tmp_path / "out/seed_03.evals.jsonl").exists()
    # A compatible completed run is skipped without loading the benchmark.
    monkeypatch.setattr(entry, "NASBench201API", lambda *a, **k: pytest.fail("benchmark loaded"))
    entry.main()


@pytest.mark.parametrize("component,cls", [("moaco", MOACOProposalComponent),
                                           ("mopso", MOPSOProposalComponent)])
def test_rejected_component_proposals_do_not_prevent_encoding_budget(component, cls, monkeypatch):
    cfg = load_config(component, "cifar10")
    cfg.update(seed=4, mu=10, lam=10, max_unique=20, max_generations=1)
    original = cls.propose

    def duplicate(self, population, *args, **kwargs):
        proposal = original(self, population, *args, **kwargs)
        return replace(proposal, architecture=tuple(population[0]))

    monkeypatch.setattr(cls, "propose", duplicate)
    result = search(run_nsga2.nsga2_run_config(cfg, 4), CountingEvaluator(), make_rngs(4), ListLogger())
    assert result["achieved_unique"] == 20 and result["n_duplicates"] > 0


@pytest.mark.parametrize("component,cls", [("moaco", MOACOProposalComponent),
                                           ("mopso", MOPSOProposalComponent)])
def test_encoding_component_runs_are_reproducible_and_repair_proposals(component, cls, monkeypatch):
    cfg = load_config(component, "cifar10")
    cfg.update(seed=7, mu=10, lam=10, max_unique=25, max_generations=5)
    original = cls.propose

    def disconnected(self, *args, **kwargs):
        return replace(original(self, *args, **kwargs), architecture=(0, 0, 0, 0, 0, 0))

    monkeypatch.setattr(cls, "propose", disconnected)
    def execute():
        logger = ListLogger()
        result = search(run_nsga2.nsga2_run_config(cfg, 7), CountingEvaluator(), make_rngs(7), logger)
        return result, logger.records

    first, records = execute()
    second, repeated = execute()
    assert first == second and records == repeated
    assert first["n_repaired"] > 0 and first["achieved_unique"] == 25


@pytest.mark.parametrize("component", ["moaco", "mopso"])
def test_component_initial_population_keeps_distinct_equivalent_encodings(component):
    first, alias = (0, 0, 0, 1, 0, 0), (0, 0, 0, 1, 0, 1)
    assert canonical_hash(first) == canonical_hash(alias) and first != alias
    cfg = load_config(component, "cifar10")
    cfg.update(seed=2, mu=2, lam=2, max_unique=2, max_generations=0)
    evaluator = CountingEvaluator()
    result = search(run_nsga2.nsga2_run_config(cfg, 2), evaluator, make_rngs(2), ListLogger(),
                    initial_population_override=np.asarray([first, alias]))
    assert result["achieved_unique"] == evaluator.n_calls() == 2


@pytest.mark.parametrize("component", ["moaco", "mopso"])
def test_full_config_reaches_1000_encoding_budget_with_mock(component):
    cfg = load_config(component, "cifar10")
    evaluator, logger = CountingEvaluator(), ListLogger()
    result = search(run_nsga2.nsga2_run_config(cfg, 0), evaluator, make_rngs(0), logger)
    assert result["stopped_by"] == "max_unique"
    assert result["achieved_unique"] == evaluator.n_unique() == evaluator.n_calls() == 1000
    assert all(row["component_proposals"] <= 12 for row in logger.records
               if row.get("generation", 0) > 0)


@pytest.mark.parametrize("entry", [run_nsga2, run_method])
@pytest.mark.parametrize("suffix", [".jsonl.part", ".evals.jsonl", ".evals.jsonl.part"])
def test_component_preserves_partial_and_orphaned_outputs(tmp_path, monkeypatch, entry, suffix):
    cfg = load_config("moaco", "cifar10")
    cfg.update(seeds=[0], output_dir=str(tmp_path / "out"))
    out = tmp_path / "out"
    out.mkdir()
    existing = out / ("seed_00" + suffix)
    existing.write_text("preserve")
    path = tmp_path / "nsga2_moaco.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(entry, "NASBench201API", lambda *a, **k: pytest.fail("benchmark loaded"))
    monkeypatch.setattr(sys, "argv", ["runner", "--config", str(path)])
    with pytest.raises(FileExistsError):
        entry.main()
    assert existing.read_text() == "preserve"
    with pytest.raises(ValueError, match="overwrite"):
        run_nsga2.guard_component_outputs(out / "seed_00.jsonl", cfg, True)
