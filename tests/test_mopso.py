"""Mock-data tests for the approved categorical-logit MOPSO component."""
import inspect

import numpy as np
import pytest

from src.operators.mopso import (
    MOPSOParameters,
    Particle,
    clip_velocity,
    initialize_particle,
    move_particle,
    move_population,
    operation_probabilities,
    sample_position,
    select_leader,
    select_survivors,
    update_personal_best,
    update_velocity,
)


PARAMS = MOPSOParameters(inertia=0.5, cognitive=1.0, social=1.0, velocity_limit=2.0)


def _particle(particle_id, position, objectives, violation=0.0, velocity=None):
    return initialize_particle(
        position, objectives, violation, particle_id=particle_id,
        velocity_limit=PARAMS.velocity_limit, velocity=velocity,
    )


def test_parameters_are_required_and_validated_without_defaults():
    signature = inspect.signature(MOPSOParameters)
    assert all(parameter.default is inspect.Parameter.empty
               for parameter in signature.parameters.values())
    with pytest.raises(ValueError, match="finite non-negative"):
        MOPSOParameters(np.nan, 1.0, 1.0, 2.0)
    with pytest.raises(ValueError, match="velocity_limit must be positive"):
        MOPSOParameters(0.5, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="finite non-negative"):
        MOPSOParameters(0.5, -1.0, 1.0, 2.0)


def test_particle_initializes_six_by_five_velocity_and_aligned_personal_best():
    position = (0, 1, 2, 3, 4, 0)
    particle = _particle(7, position, (0.4, 30.0), 0.25)
    assert particle.particle_id == 7
    assert particle.position == position
    assert particle.personal_best_position == position
    assert particle.personal_best_objectives == (0.4, 30.0)
    assert particle.personal_best_violation == 0.25
    assert particle.velocity.shape == (6, 5)
    np.testing.assert_array_equal(particle.velocity, np.zeros((6, 5)))
    assert not particle.velocity.flags.writeable


def test_velocity_clipping_handles_all_dimensions_without_mutating_input():
    velocity = np.asarray([[-5, -2, -1, 0, 1]] * 6, dtype=float)
    original = velocity.copy()
    clipped = clip_velocity(velocity, 2.0)
    np.testing.assert_array_equal(clipped[0], [-2, -2, -1, 0, 1])
    np.testing.assert_array_equal(clipped, np.tile([-2, -2, -1, 0, 1], (6, 1)))
    np.testing.assert_array_equal(velocity, original)
    assert clipped is not velocity


def test_probabilities_are_finite_normalized_and_valid_for_equal_and_zero_logits():
    probabilities = operation_probabilities(np.zeros((6, 5)), 3.0)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(probabilities, np.full((6, 5), 0.2))

    equal = operation_probabilities(np.full((6, 5), 1e200), 4.0)
    np.testing.assert_allclose(equal, np.full((6, 5), 0.2))


def test_probabilities_follow_softmax_of_clipped_scores():
    velocity = np.asarray([[1000.0, 1.0, -1000.0, 0.0, 0.0]] * 6)
    probabilities = operation_probabilities(velocity, 2.0)
    expected_logits = np.asarray([2.0, 1.0, -2.0, 0.0, 0.0])
    expected = np.exp(expected_logits - expected_logits.max())
    expected /= expected.sum()
    np.testing.assert_allclose(probabilities, np.tile(expected, (6, 1)))


def test_sampled_position_has_six_valid_codes_and_is_seed_reproducible():
    velocity = np.arange(30, dtype=float).reshape(6, 5) / 10
    first = sample_position(velocity, 2.0, np.random.default_rng(44))
    second = sample_position(velocity, 2.0, np.random.default_rng(44))
    assert first == second
    assert len(first) == 6 and all(0 <= code < 5 for code in first)


def test_different_seeds_can_change_positions_when_probabilities_are_stochastic():
    first = sample_position(np.zeros((6, 5)), 2.0, np.random.default_rng(1))
    second = sample_position(np.zeros((6, 5)), 2.0, np.random.default_rng(2))
    assert first != second


def test_velocity_update_uses_one_hot_attraction_clipping_and_supplied_rng():
    position = (0, 0, 0, 0, 0, 0)
    pbest = (1, 0, 0, 0, 0, 0)
    leader = (2, 0, 0, 0, 0, 0)
    initial_velocity = np.zeros((6, 5))
    actual_rng = np.random.default_rng(17)
    reference_rng = np.random.default_rng(17)

    updated = update_velocity(
        position, pbest, leader, initial_velocity,
        inertia=0.5, cognitive=2.0, social=1.0, velocity_limit=1.5,
        rng=actual_rng,
    )

    # Hand calculation for edge 0: r1=0.84507479, r2=0.42816450.
    # Starting from zero, op 0 receives -2*r1-r2 and is clipped to -1.5;
    # op 1 receives +2*r1; op 2 receives +r2. Other edges have no attraction.
    r1 = reference_rng.random(6)
    r2 = reference_rng.random(6)
    expected = np.zeros((6, 5))
    expected[0, 0] = np.clip(-2.0 * r1[0] - r2[0], -1.5, 1.5)
    expected[0, 1] = np.clip(2.0 * r1[0], -1.5, 1.5)
    expected[0, 2] = np.clip(r2[0], -1.5, 1.5)
    np.testing.assert_allclose(updated, expected)
    np.testing.assert_allclose(updated[0], [-1.5, 1.5, 0.4281645, 0.0, 0.0], atol=1e-7)

    # Independently compute the categorical probabilities and replay the six
    # choices from the same reference stream to check the complete one-move.
    shifted = expected - expected.max(axis=1, keepdims=True)
    p = np.exp(shifted)
    p /= p.sum(axis=1, keepdims=True)
    expected_position = tuple(int(reference_rng.choice(5, p=row)) for row in p)
    moved = sample_position(updated, 1.5, actual_rng)
    assert moved == expected_position
    assert len(moved) == 6 and all(0 <= code < 5 for code in moved)


def test_move_particle_keeps_id_and_personal_best_and_returns_updated_velocity():
    particle = _particle(3, (0, 0, 0, 0, 0, 0), (1.0, 2.0))
    moved = move_particle(
        particle, (1, 1, 1, 1, 1, 1),
        inertia=0.5, cognitive=1.0, social=1.0, velocity_limit=2.0,
        rng=np.random.default_rng(9),
    )
    assert moved.particle_id == particle.particle_id
    assert moved.personal_best_position == particle.personal_best_position
    assert moved.personal_best_objectives == particle.personal_best_objectives
    assert moved.velocity.shape == (6, 5)
    assert np.isfinite(moved.velocity).all()
    assert np.max(np.abs(moved.velocity)) <= 2.0
    assert len(moved.position) == 6 and all(0 <= code < 5 for code in moved.position)
    np.testing.assert_array_equal(particle.velocity, np.zeros((6, 5)))


def test_full_movement_and_survivor_selection_keep_velocity_with_its_particle():
    parent = _particle(40, (0, 0, 0, 0, 0, 0), (0.0, 2.0))
    other = _particle(41, (1, 1, 1, 1, 1, 1), (2.0, 0.0))
    rng = np.random.default_rng(551)
    moved_parent = move_particle(
        parent, other.position,
        inertia=0.5, cognitive=1.0, social=1.0, velocity_limit=2.0, rng=rng,
    )
    moved_parent = update_personal_best(
        moved_parent, moved_parent.position, (0.1, 1.5), 0.0
    )
    assert moved_parent.position != parent.position

    survivor_rows = [moved_parent, other]
    objectives = np.asarray([[0.1, 1.5], [2.0, 0.0]])
    survivors, indices, _, _ = select_survivors(
        survivor_rows, objectives, np.zeros(2), 1
    )
    assert indices.tolist() == [0]
    assert survivors[0].particle_id == 40
    assert survivors[0].position == moved_parent.position
    np.testing.assert_array_equal(survivors[0].velocity, moved_parent.velocity)
    assert survivors[0].personal_best_position == moved_parent.personal_best_position


def test_leader_selection_uses_only_cdp_rank_one_and_is_seeded():
    objectives = np.asarray([[2.0, 2.0], [0.0, 0.0], [5.0, 5.0]])
    violations = np.asarray([0.0, 1.0, 2.0])
    chosen = [select_leader(objectives, violations, np.random.default_rng(seed))
              for seed in range(30)]
    assert set(chosen) == {0}
    assert select_leader(objectives, violations, np.random.default_rng(18)) == \
        select_leader(objectives, violations, np.random.default_rng(18))


def test_leader_selection_equal_positive_violations_are_both_rank_one():
    objectives = np.asarray([[0.0, 0.0], [100.0, 100.0], [20.0, 20.0]])
    violations = np.asarray([1.0, 1.0, 2.0])
    leaders = {select_leader(objectives, violations, np.random.default_rng(seed))
               for seed in range(100)}
    assert leaders == {0, 1}


@pytest.mark.parametrize(
    "objectives,violations",
    [
        (np.empty((0, 2)), np.empty(0)),
        (np.asarray([[1.0, 2.0]]), np.empty(0)),
    ],
)
def test_leader_selection_rejects_empty_or_misaligned_inputs(objectives, violations):
    with pytest.raises(ValueError):
        select_leader(objectives, violations, np.random.default_rng(0))


def test_personal_best_is_replaced_when_new_candidate_cdp_dominates():
    particle = _particle(0, (0, 0, 0, 0, 0, 0), (2.0, 2.0), 1.0)
    new_position = (1, 1, 1, 1, 1, 1)
    updated = update_personal_best(particle, new_position, (99.0, 99.0), 0.0)
    assert updated.position == new_position
    assert updated.personal_best_position == new_position
    assert updated.personal_best_objectives == (99.0, 99.0)
    assert updated.personal_best_violation == 0.0


def test_personal_best_retains_incumbent_when_new_candidate_is_dominated():
    particle = _particle(0, (0, 0, 0, 0, 0, 0), (1.0, 1.0), 0.0)
    new_position = (1, 1, 1, 1, 1, 1)
    updated = update_personal_best(particle, new_position, (0.0, 0.0), 2.0)
    assert updated.position == new_position
    assert updated.personal_best_position == particle.position
    assert updated.personal_best_objectives == (1.0, 1.0)


def test_personal_best_retains_incumbent_on_mutual_nondominance_or_equal_values():
    particle = _particle(0, (0, 0, 0, 0, 0, 0), (1.0, 3.0), 0.0)
    incomparable = update_personal_best(particle, (1, 1, 1, 1, 1, 1), (2.0, 2.0), 0.0)
    assert incomparable.personal_best_position == particle.position

    equal_positive = _particle(1, (0, 0, 0, 0, 0, 0), (9.0, 9.0), 2.0)
    equal = update_personal_best(equal_positive, (2, 2, 2, 2, 2, 2), (1.0, 1.0), 2.0)
    assert equal.personal_best_position == equal_positive.position
    assert equal.personal_best_objectives == equal_positive.personal_best_objectives

    identical = update_personal_best(particle, particle.position, (1.0, 3.0), 0.0)
    assert identical.personal_best_position == particle.position


def test_personal_best_prefers_lower_violation_even_when_objectives_are_worse():
    particle = _particle(0, (0, 0, 0, 0, 0, 0), (0.0, 0.0), 2.0)
    updated = update_personal_best(particle, (1, 1, 1, 1, 1, 1), (10.0, 10.0), 1.0)
    assert updated.personal_best_position == updated.position
    assert updated.personal_best_violation == 1.0


def test_repaired_evaluated_position_keeps_moved_velocity_and_identity():
    original = _particle(12, (1, 0, 0, 0, 0, 0), (2.0, 2.0), 0.0)
    moved = move_particle(
        original, (2, 2, 2, 2, 2, 2),
        inertia=0.5, cognitive=1.0, social=1.0, velocity_limit=2.0,
        rng=np.random.default_rng(6),
    )
    repaired_position = (1, 0, 0, 1, 0, 0)
    accepted = update_personal_best(moved, repaired_position, (1.0, 1.0), 0.0)
    np.testing.assert_array_equal(accepted.velocity, moved.velocity)
    assert accepted.position == repaired_position
    assert accepted.particle_id == original.particle_id
    assert accepted.personal_best_position == repaired_position


def test_survivor_selection_preserves_each_survivor_velocity_and_particle_id():
    velocities = [np.full((6, 5), 0.75), np.full((6, 5), -0.5), np.full((6, 5), 1.25)]
    particles = [
        _particle(10 + i, (i, i, i, i, i, i), (float(i + 1), float(i + 1)),
                  velocity=velocities[i])
        for i in range(3)
    ]
    objectives = np.asarray([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])
    survivors, indices, ranks, crowding = select_survivors(
        particles, objectives, np.zeros(3), 2
    )
    assert len(survivors) == 2
    for survivor, source_index in zip(survivors, indices):
        assert survivor.particle_id == particles[int(source_index)].particle_id
        np.testing.assert_array_equal(survivor.velocity, velocities[int(source_index)])
    assert ranks.shape == crowding.shape == (3,)


def test_move_population_preserves_order_and_reports_rank_one_leader_rows():
    particles = [
        _particle(0, (0, 0, 0, 0, 0, 0), (0.0, 1.0)),
        _particle(1, (1, 1, 1, 1, 1, 1), (1.0, 0.0)),
        _particle(2, (2, 2, 2, 2, 2, 2), (2.0, 2.0), 1.0),
    ]
    moved, leaders = move_population(
        particles, np.asarray([[0, 1], [1, 0], [2, 2]], dtype=float),
        np.asarray([0.0, 0.0, 1.0]), inertia=0.5, cognitive=1.0,
        social=1.0, velocity_limit=2.0, rng=np.random.default_rng(15),
    )
    assert [p.particle_id for p in moved] == [0, 1, 2]
    assert leaders.shape == (3,)
    assert set(leaders.tolist()) <= {0, 1}


@pytest.mark.parametrize("velocity", [np.zeros((6, 4)), np.full((6, 5), np.inf)])
def test_invalid_velocity_dimensions_and_nonfinite_values_raise(velocity):
    with pytest.raises(ValueError, match="velocity"):
        clip_velocity(velocity, 2.0)


def test_invalid_architecture_and_particle_metadata_raise():
    with pytest.raises(ValueError, match="invalid architecture"):
        _particle(0, (0, 0, 0, 0, 0), (1.0, 1.0))
    with pytest.raises(ValueError, match="non-negative integer"):
        _particle(-1, (0, 0, 0, 0, 0, 0), (1.0, 1.0))
    with pytest.raises(ValueError, match="two finite numbers"):
        _particle(0, (0, 0, 0, 0, 0, 0), (1.0, np.nan))
    with pytest.raises(ValueError, match="non-negative"):
        _particle(0, (0, 0, 0, 0, 0, 0), (1.0, 1.0), -1.0)


def test_mismatched_population_metadata_and_invalid_rng_are_rejected():
    particle = _particle(0, (0, 0, 0, 0, 0, 0), (1.0, 1.0))
    with pytest.raises(ValueError, match="equal lengths"):
        move_population([particle], np.empty((0, 2)), np.empty(0),
                        inertia=0.5, cognitive=1.0, social=1.0,
                        velocity_limit=2.0, rng=np.random.default_rng(0))
    with pytest.raises(TypeError, match="Particle"):
        select_survivors([object()], np.asarray([[1.0, 1.0]]), np.zeros(1), 1)
    with pytest.raises(ValueError, match="equal lengths"):
        select_survivors([particle], np.asarray([[1.0, 1.0]]), np.empty(0), 1)
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        sample_position(np.zeros((6, 5)), 2.0, object())
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        select_leader(np.asarray([[1.0, 1.0]]), np.zeros(1), object())


def test_move_population_rejects_empty_population():
    with pytest.raises(ValueError, match="non-empty"):
        move_population([], np.empty((0, 2)), np.empty(0),
                        inertia=0.5, cognitive=1.0, social=1.0,
                        velocity_limit=2.0, rng=np.random.default_rng(0))
