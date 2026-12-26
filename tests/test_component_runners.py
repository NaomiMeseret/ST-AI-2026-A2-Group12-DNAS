"""Exercise the real experiment entry points with a counting evaluator only."""
import json
import sys
from dataclasses import replace

import pytest

from experiments import run_method, run_nsga2
from src.proposal_components import MOACOProposalComponent, MOPSOProposalComponent
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def component_config(component, output):
    config = {
        "variant": "main", "seeds": [3], "dataset": "cifar100",
        "output_dir": str(output), "mu": 10, "lam": 10,
        "max_generations": 1, "max_unique": 20, "max_proposals": 200,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "genotype_aware_selection": False, "repair_enabled": True,
        "cache_enabled": True, "hash_dedup": True, "class_wrapper": True,
    }
    if component == "moaco":
        config.update(moaco_enabled=True, moaco_alpha=1.2, moaco_beta=0.0,
                      moaco_tau0=1.0, moaco_rho=0.2, moaco_tau_min=1e-6, moaco_gamma=0.3)
    elif component == "mopso":
        # Synthetic test inputs, not approved experiment coefficients.
        config.update(mopso_enabled=True, mopso_inertia=0.5, mopso_cognitive=1.0,
                      mopso_social=1.5, mopso_velocity_limit=2.0)
    return config


@pytest.mark.parametrize("entry", ["nsga2", "method"])
@pytest.mark.parametrize("component", ["moaco", "mopso", "full"])
def test_runner_activates_component_and_preserves_accounting(tmp_path, monkeypatch, entry, component):
    module = run_nsga2 if entry == "nsga2" else run_method
    datasets, calls = [], []

    class MockEvaluator(CountingEvaluator):
        def __init__(self, api=None, dataset="cifar10-valid", cache_enabled=True):
            super().__init__(cache_enabled)
            datasets.append(dataset)

    monkeypatch.setattr(module, "NASBench201API", lambda *a, **kw: object())
    monkeypatch.setattr(module, "Evaluator", MockEvaluator)
    for cls in (MOACOProposalComponent, MOPSOProposalComponent):
        original = cls.propose
        def tracked(self, *args, _original=original, **kwargs):
            calls.append((self.name, getattr(self, "parameters", None),
                          getattr(self, "alpha", None)))
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(cls, "propose", tracked)

    output = tmp_path / "out"
    cfg = component_config(component, output)
    path = tmp_path / f"nsga2_{component}.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, "argv", ["runner", "--config", str(path)])

    def execute():
        module.main()
        log = next(output.rglob("seed_03.jsonl"))
        return [json.loads(line) for line in log.read_text().splitlines()]

    first = execute()
    assert datasets == ["cifar100"]
    header = first[0]
    assert header["component"] == ("none" if component == "full" else component)
    assert len(calls) == (0 if component == "full" else 3)
    if component == "moaco":
        assert all(name == "moaco" and alpha == 1.2 for name, _, alpha in calls)
        assert {k: header["moaco"][k] for k in ("alpha", "beta", "tau0", "rho", "tau_min", "gamma")} == {
            "alpha": 1.2, "beta": 0.0, "tau0": 1.0, "rho": 0.2, "tau_min": 1e-6, "gamma": 0.3,
        }
    if component == "mopso":
        assert all(name == "mopso" and params.social == 1.5 for name, params, _ in calls)
        assert {k: header["mopso"][k] for k in ("inertia", "cognitive", "social", "velocity_limit")} == {
            "inertia": 0.5, "cognitive": 1.0, "social": 1.5, "velocity_limit": 2.0,
        }
    generation = next(r for r in first if r.get("generation") == 1)
    assert generation["component_proposals"] == (0 if component == "full" else 3)
    assert generation["archive"]["benchmark_calls"] == generation["n_unique"]
    assert generation["n_unique"] <= 20
    assert generation["archive"]["mode"] == "class"

    # Independent output paths, identical seed and inputs.
    cfg["output_dir"] = str(tmp_path / "repeat")
    path.write_text(json.dumps(cfg))
    second = execute()
    assert [r for r in first if "generation" in r] == [r for r in second if "generation" in r]


@pytest.mark.parametrize("entry", ["nsga2", "method"])
def test_runner_rejects_mislabeled_or_incomplete_config_before_loading(tmp_path, monkeypatch, entry):
    module = run_nsga2 if entry == "nsga2" else run_method
    monkeypatch.setattr(module, "NASBench201API", lambda *a, **kw: pytest.fail("benchmark loaded"))
    cfg = component_config("full", tmp_path / "out")
    path = tmp_path / "nsga2_moaco.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, "argv", ["runner", "--config", str(path)])
    with pytest.raises(ValueError, match="moaco_enabled"):
        module.main()
    path = tmp_path / "nsga2_mopso.json"
    cfg = component_config("mopso", tmp_path / "out")
    cfg["mopso_velocity_limit"] = None
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, "argv", ["runner", "--config", str(path)])
    with pytest.raises(ValueError, match="mopso_velocity_limit"):
        module.main()


def test_unknown_component_parameters_are_rejected():
    cfg = component_config("moaco", "unused")
    cfg["moaco_alhpa"] = 2
    with pytest.raises(ValueError, match="unsupported component"):
        run_nsga2.nsga2_run_config(cfg, 0)


def test_method_preflights_all_configs_before_loading(tmp_path, monkeypatch):
    paths = []
    for name in ("full", "mopso"):
        cfg = component_config(name, tmp_path / name)
        if name == "mopso":
            cfg["mopso_velocity_limit"] = None
        path = tmp_path / f"nsga2_{name}.json"
        path.write_text(json.dumps(cfg))
        paths.append(str(path))
    monkeypatch.setattr(run_method, "NASBench201API", lambda *a, **kw: pytest.fail("benchmark loaded"))
    monkeypatch.setattr(sys, "argv", ["runner", "--config", *paths])
    with pytest.raises(ValueError, match="mopso_velocity_limit"):
        run_method.main()


@pytest.mark.parametrize("entry", ["nsga2", "method"])
def test_existing_mislabeled_run_is_not_silently_skipped(tmp_path, monkeypatch, entry):
    module = run_nsga2 if entry == "nsga2" else run_method
    monkeypatch.setattr(module, "NASBench201API", lambda *a, **kw: pytest.fail("benchmark loaded"))
    output = tmp_path / "out"
    cfg = component_config("moaco", output)
    path = tmp_path / "nsga2_moaco.json"
    path.write_text(json.dumps(cfg))
    log_dir = output if entry == "nsga2" else output
    log_dir.mkdir()
    (log_dir / "seed_03.jsonl").write_text(json.dumps({"component": "none", "config": {}}) + "\n")
    monkeypatch.setattr(sys, "argv", ["runner", "--config", str(path)])
    with pytest.raises(ValueError, match="did not record"):
        module.main()


@pytest.mark.parametrize("component,cls", [
    ("moaco", MOACOProposalComponent), ("mopso", MOPSOProposalComponent),
])
def test_component_proposals_use_shared_repair_and_class_cache(monkeypatch, component, cls):
    original = cls.propose
    count = 0

    def propose(self, population, *args):
        nonlocal count
        proposal = original(self, population, *args)
        count += 1
        if count == 1:
            return replace(proposal, architecture=(0, 0, 0, 0, 0, 0))
        if count == 2:
            return replace(proposal, architecture=tuple(population[0]))
        return proposal

    monkeypatch.setattr(cls, "propose", propose)
    base = CountingEvaluator()
    monkeypatch.setattr(run_method, "make_evaluator", lambda *a: base)
    cfg = component_config(component, "unused")
    logger = ListLogger()
    result = run_method.run_one(cfg, 3, "cifar100", None, logger, None)
    generation = next(r for r in logger.records if r.get("generation") == 1)
    assert generation["n_infeasible"] >= 1
    assert generation["n_repaired"] >= 1
    assert generation["n_duplicates"] >= 1
    assert generation["archive"]["cache_hits"] >= 1
    assert base.n_calls() == result["achieved_unique"] <= cfg["max_unique"]
