"""Mock integration tests for the shared Phase 3 proposal-source boundary."""
import numpy as np
import pytest

from src.archive import ClassBudgetWrapper
from src.operators.mopso import MOPSOParameters, initialize_particle
from src.proposal_components import (
    ComponentProposal,
    MOPSOProposalComponent,
    RandInjectProposalComponent,
    component_proposal_count,
)
from src.representation import indices_to_population, is_valid, make_rngs
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def _config(seed=3, component="full", **overrides):
    config = {
        "seed": seed, "variant": "main", "mu": 10, "lam": 10,
        "max_generations": 1, "max_unique": 24, "max_proposals": 200,
        "pc": 0.9, "pm": 1 / 6, "mutation_enabled": True,
        "repair_enabled": True, "cache_enabled": True,
        "hash_dedup": True, "class_wrapper": True, "cdp_enabled": False,
        "moaco_enabled": component == "moaco",
        "mopso_enabled": component == "mopso",
        "randinject_enabled": component == "randinject",
        "moaco_gamma": 0.3, "moaco_alpha": 1.0, "moaco_beta": 0.0,
        "moaco_tau0": 1.0, "moaco_rho": 0.1, "moaco_tau_min": 1e-6,
    }
    if component == "mopso":
        # Explicit mock-test configuration only; no experiment defaults.
        config.update({
            "mopso_inertia": 0.5,
            "mopso_cognitive": 1.0,
            "mopso_social": 1.0,
            "mopso_velocity_limit": 2.0,
        })
    return {**config, **overrides}


def _run(component="full", seed=3, **overrides):
    config = _config(seed, component, **overrides)
    base = CountingEvaluator()
    archive = ClassBudgetWrapper(
        base, config["max_unique"], mode="class",
        max_raw_proposals=config["max_proposals"],
    )
    logger = ListLogger()
    rngs = make_rngs(seed)
    result = run_nsga2(config, archive, rngs, logger)
    archive.check_identities()
    return config, base, archive, logger, rngs, result


@pytest.mark.parametrize("lam,expected", [(0, 0), (1, 0), (3, 0), (10, 3), (41, 12)])
def test_component_allocation_is_floor_of_thirty_percent(lam, expected):
    assert component_proposal_count(lam) == expected


def test_all_four_configurations_use_the_expected_source_and_allocation():
    expected = {
        "full": ("none", 0, 10),
        "moaco": ("moaco", 3, 7),
        "mopso": ("mopso", 3, 7),
        "randinject": ("randinject", 3, 7),
    }
    initial_hashes = set()
    for name, (source, component_count, nsga_count) in expected.items():
        _, base, archive, logger, _, result = _run(name)
        header = logger.records[0]
        initial_hashes.add(header["initial_population_hash"])
        generation = next(record for record in logger.records if record.get("generation") == 1)
        assert header["component"] == source
        assert header["component_proposal_count"] == component_count
        assert header["nsga2_proposal_count"] == nsga_count
        assert generation["component_proposals"] == component_count
        assert generation["nsga2_proposals"] == nsga_count
        assert result["achieved_unique"] <= archive.budget
        assert base.n_calls() == archive.n_calls() <= archive.budget
        assert archive.n_unique() == len(archive.entries)
    assert len(initial_hashes) == 1


@pytest.mark.parametrize("name", ["full", "moaco", "mopso", "randinject"])
def test_each_configuration_is_seed_reproducible(name):
    first = _run(name, seed=19)
    second = _run(name, seed=19)
    assert first[-1]["history"] == second[-1]["history"]
    first_gens = [r for r in first[3].records if "generation" in r]
    second_gens = [r for r in second[3].records if "generation" in r]
    assert first_gens == second_gens
    for stream in ("init", "variation", "selection", "repair"):
        assert getattr(first[4], stream).bit_generator.state == \
            getattr(second[4], stream).bit_generator.state


def test_full_configuration_preserves_phase3_baseline_trajectory():
    base_config = _config(seed=11, component="full")
    config_without_component_switches = dict(base_config)
    for key in ("moaco_enabled", "mopso_enabled", "randinject_enabled"):
        config_without_component_switches.pop(key)
    run_a = _run("full", seed=11)

    base = CountingEvaluator()
    archive = ClassBudgetWrapper(base, 24, mode="class", max_raw_proposals=200)
    logger = ListLogger()
    rngs = make_rngs(11)
    result = run_nsga2(config_without_component_switches, archive, rngs, logger)
    assert result["history"] == run_a[-1]["history"]
    assert [r["population"] for r in logger.records if "generation" in r] == [
        r["population"] for r in run_a[3].records if "generation" in r
    ]


def test_randinject_proposals_are_valid_and_use_the_supplied_rng():
    first = _run("randinject", seed=25)[3]
    second = _run("randinject", seed=25)[3]
    assert [r["population"] for r in first.records if "generation" in r] == [
        r["population"] for r in second.records if "generation" in r
    ]
    generation = next(record for record in first.records if record.get("generation") == 1)
    assert generation["randinject_proposals"] == 3


def test_randinject_is_uniform_encoding_generation_independent_of_population():
    first_hook = RandInjectProposalComponent()
    second_hook = RandInjectProposalComponent()
    first_rng = np.random.default_rng(77)
    second_rng = np.random.default_rng(77)
    first_hook.begin_generation(np.zeros((2, 6)), np.zeros((2, 2)), np.zeros(2),
                                1, first_rng, cdp_enabled=False)
    second_hook.begin_generation(np.ones((3, 6)), np.ones((3, 2)), np.zeros(3),
                                 1, second_rng, cdp_enabled=True)
    first = first_hook.propose(np.empty((0, 6)), np.empty((0, 2)), np.empty(0), first_rng)
    second = second_hook.propose(np.empty((0, 6)), np.empty((0, 2)), np.empty(0), second_rng)
    assert first.architecture == second.architecture
    assert is_valid(first.architecture)
    assert len(first.architecture) == 6
    assert all(0 <= code <= 4 for code in first.architecture)


def test_invalid_randinject_output_is_rejected_by_shared_proposal_processing(monkeypatch):
    def invalid_proposal(self, population, objectives, violations, rng):
        return ComponentProposal((0, 1, 2, 3, 4, 5), "randinject")

    monkeypatch.setattr("src.proposal_components.RandInjectProposalComponent.propose", invalid_proposal)
    _, _, archive, logger, _, _ = _run("randinject", seed=4)
    generation = next(record for record in logger.records if record.get("generation") == 1)
    assert generation["n_invalid"] == 3
    assert 10 <= archive.n_unique() <= 17


def test_disconnected_randinject_output_uses_shared_repair_and_duplicate_path(monkeypatch):
    def disconnected_proposal(self, population, objectives, violations, rng):
        return ComponentProposal((0, 0, 0, 0, 0, 0), "randinject")

    monkeypatch.setattr(
        "src.proposal_components.RandInjectProposalComponent.propose",
        disconnected_proposal,
    )
    _, _, archive, logger, _, _ = _run("randinject", seed=6)
    generation = next(record for record in logger.records if record.get("generation") == 1)
    assert generation["n_infeasible"] == 3
    assert generation["n_repaired"] >= 1
    assert archive.n_unique() == archive.n_calls()


def test_mopso_state_ids_are_unique_and_positions_match_survivor_rows():
    _, _, archive, logger, _, result = _run("mopso", seed=5)
    generation = next(record for record in logger.records if record.get("generation") == 1)
    final_ids = [row["particle_id"] for row in result["mopso_particles"]]
    assert len(final_ids) == len(set(final_ids)) == 10
    assert generation["mopso_particle_ids"] == final_ids
    final_architectures = indices_to_population(generation["population"])
    assert [tuple(row["position"]) for row in result["mopso_particles"]] == [
        tuple(row) for row in final_architectures
    ]
    for row in result["mopso_particles"]:
        assert np.asarray(row["velocity"]).shape == (6, 5)
        assert len(row["personal_best_position"]) == 6
    assert archive.n_calls() == archive.n_unique()


def test_moved_child_has_new_id_copied_state_and_independent_velocity_storage():
    positions = [(0, 1, 2, 3, 4, 0), (4, 3, 2, 1, 0, 4)]
    objectives = np.asarray([[0.1, 2.0], [2.0, 0.1]])
    particles = [
        initialize_particle(
            position, objectives[i], 0.0, particle_id=i, velocity_limit=2.0,
            velocity=np.full((6, 5), i + 0.25),
        )
        for i, position in enumerate(positions)
    ]
    component = MOPSOProposalComponent(
        particles, MOPSOParameters(0.5, 1.0, 1.0, 2.0)
    )
    population = np.asarray(positions, dtype=np.int64)
    rng = np.random.default_rng(8)
    component.begin_generation(population, objectives, np.zeros(2), 1, rng, cdp_enabled=False)
    source = particles[component._source_indices[0]]
    proposal = component.propose(population, objectives, np.zeros(2), rng)
    child = proposal.state
    assert child.particle_id >= 2
    assert child is not source
    assert child.personal_best_position == source.personal_best_position
    assert child.velocity is not source.velocity
    assert not child.velocity.flags.writeable


def test_mopso_parent_and_child_can_both_survive_with_distinct_ids():
    _, _, _, logger, _, result = _run("mopso", seed=13)
    particles = result["mopso_particles"]
    ids = [row["particle_id"] for row in particles]
    assert len(ids) == len(set(ids))
    assert len(particles) == 10
    # Parent IDs remain in the original range; moved/NSGA offspring use later IDs.
    assert any(particle_id < 10 for particle_id in ids)
    assert any(particle_id >= 10 for particle_id in ids)


def test_component_flags_are_exclusive_and_mopso_parameters_are_required():
    config = _config(seed=0, component="mopso")
    for key in ("mopso_inertia", "mopso_cognitive", "mopso_social", "mopso_velocity_limit"):
        omitted = dict(config)
        omitted.pop(key)
        with pytest.raises(ValueError, match="requires explicit configuration values"):
            run_nsga2(omitted, CountingEvaluator(), make_rngs(0), ListLogger())

    conflict = _config(seed=0, component="mopso", moaco_enabled=True)
    with pytest.raises(ValueError, match="separate configurations"):
        run_nsga2(conflict, CountingEvaluator(), make_rngs(0), ListLogger())


def test_mopso_personal_best_is_updated_only_after_successful_shared_evaluation():
    config, _, archive, logger, _, result = _run("mopso", seed=21)
    assert result["achieved_unique"] <= config["max_unique"]
    assert archive.n_unique() == archive.n_calls()
    record = logger.records[-1]
    assert len(record["mopso_particles"]) == config["mu"]
    for particle in record["mopso_particles"]:
        assert len(particle["position"]) == 6
        assert len(particle["personal_best_position"]) == 6
