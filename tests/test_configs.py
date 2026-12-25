"""The 28 core revision configs match docs/protocol.md.

Run set: 9 methods x 3 datasets + NSGA-II-Diversity on CIFAR-10 = 28 configs,
30 seeds each = 840 runs. These tests read configs/revision/ only; they need
no benchmark file.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REVISION = ROOT / "configs" / "revision"
DATASETS = ("cifar10", "cifar100", "ImageNet16-120")
SEEDS = list(range(30))
METHODS = ("nsga2_repair", "nsga2_no_repair", "nsga2_mutation_off", "nsga2_crossover_off",
           "nsga2_cache_off", "random_search", "rea", "moead", "zc_rank")
EXPECTED = [(d, m) for d in DATASETS for m in METHODS] + [("cifar10", "nsga2_diversity")]
ADDITIONAL_EXPERIMENTS = [("cifar10", "nsga2_latency")]

# variant name written in each config (NSGA-II ties it to the switches)
VARIANT = {"nsga2_repair": "main", "nsga2_no_repair": "no_repair",
           "nsga2_mutation_off": "mutation_off", "nsga2_crossover_off": "crossover_off",
           "nsga2_cache_off": "cache_off", "nsga2_diversity": "diversity",
           "random_search": "random_search", "rea": "rea", "moead": "moead", "zc_rank": "zc_rank"}
# The only switch each ablation changes, relative to the main method
SWITCH = {"nsga2_no_repair": ("repair_enabled", False),
          "nsga2_mutation_off": ("mutation_enabled", False),
          "nsga2_crossover_off": ("pc", 0.0),
          "nsga2_cache_off": ("cache_enabled", False),
          "nsga2_diversity": ("genotype_aware_selection", True)}


def load(dataset, method):
    return json.loads((REVISION / dataset / f"{method}.json").read_text())


def all_configs():
    return {(d, m): load(d, m) for d, m in EXPECTED}


def test_revision_config_inventory_includes_core_and_latency_extension():
    found = sorted(p.relative_to(REVISION).as_posix() for p in REVISION.rglob("*.json"))
    expected = EXPECTED + ADDITIONAL_EXPERIMENTS
    assert found == sorted(f"{d}/{m}.json" for d, m in expected)
    assert len(EXPECTED) == 28
    assert len(ADDITIONAL_EXPERIMENTS) == 1
    assert len(found) == 29


def test_latency_config_is_separate_from_the_840_run_core_inventory():
    cfg = load(*ADDITIONAL_EXPERIMENTS[0])
    assert cfg["output_dir"] == "results/raw/cifar10/nsga2_latency_cdp"
    assert cfg["cdp_enabled"] is True
    assert cfg["latency_cap"] > 0
    assert all((REVISION / d / f"{m}.json").exists() for d, m in EXPECTED)


def test_28_configs_times_30_seeds_is_840_runs():
    assert sum(len(c["seeds"]) for c in all_configs().values()) == 840


@pytest.mark.parametrize("dataset,method", EXPECTED)
def test_seeds_are_0_to_29_and_never_the_tuning_seeds(dataset, method):
    seeds = load(dataset, method)["seeds"]
    assert seeds == SEEDS
    assert not set(seeds) & set(range(100, 105))


@pytest.mark.parametrize("dataset,method", EXPECTED)
def test_budget_and_safeguard_are_the_same_for_every_method(dataset, method):
    cfg = load(dataset, method)
    assert cfg["max_unique"] == 1000
    assert cfg["max_proposals"] == 10000
    assert cfg["mu"] == 40
    assert cfg["pm"] == pytest.approx(1 / 6)


@pytest.mark.parametrize("dataset,method", EXPECTED)
def test_dataset_variant_and_output_folder_are_consistent(dataset, method):
    cfg = load(dataset, method)
    assert cfg["dataset"] == dataset
    assert cfg["variant"] == VARIANT[method]
    assert cfg["output_dir"] == f"results/raw/{dataset}/{method}"


def test_output_folders_are_unique():
    dirs = [c["output_dir"] for c in all_configs().values()]
    assert len(dirs) == len(set(dirs)) == 28


def test_diversity_runs_on_cifar10_only():
    assert (REVISION / "cifar10" / "nsga2_diversity.json").exists()
    for d in ("cifar100", "ImageNet16-120"):
        assert not (REVISION / d / "nsga2_diversity.json").exists()


@pytest.mark.parametrize("dataset,method", EXPECTED)
def test_each_ablation_changes_exactly_one_switch(dataset, method):
    cfg = load(dataset, method)
    expected = {"repair_enabled": True, "cache_enabled": True, "mutation_enabled": True}
    if method.startswith("nsga2"):
        expected.update(pc=0.9, genotype_aware_selection=False)
    if method in SWITCH:
        key, value = SWITCH[method]
        expected[key] = value
    for key, value in expected.items():
        assert cfg[key] == value, f"{dataset}/{method}: {key}"


@pytest.mark.parametrize("dataset", DATASETS)
def test_nsga2_variants_share_the_main_settings(dataset):
    main = load(dataset, "nsga2_repair")
    assert (main["lam"], main["max_generations"], main["pc"]) == (40, 24, 0.9)
    for m in METHODS[1:5]:
        cfg = load(dataset, m)
        for key in ("mu", "lam", "max_generations", "max_unique", "max_proposals", "pm", "seeds"):
            assert cfg[key] == main[key], f"{dataset}/{m}: {key}"


@pytest.mark.parametrize("dataset", DATASETS)
def test_baseline_specific_settings(dataset):
    assert load(dataset, "rea")["tournament"] == 10
    zc = load(dataset, "zc_rank")
    assert zc["n_scored"] == 5000 and zc["proxy"] == "nwot"
    assert "tournament" not in load(dataset, "moead")


@pytest.mark.parametrize("method", METHODS)
def test_settings_do_not_change_between_datasets(method):
    base = load("cifar10", method)
    for d in DATASETS[1:]:
        other = load(d, method)
        for key in base:
            if key not in ("dataset", "output_dir"):
                assert other[key] == base[key], f"{method}: {key} differs on {d}"
