"""The code must still reproduce the frozen Phase 2 trajectories (seeds 0-29).

By default 3 seeds per configuration are checked (fast). Set
PHASE2_REFERENCE_ALL=1 to check all 30 seeds.
"""
import json
import os

import pytest

from tests.reference.phase2_reference import (
    CONFIGS, REFERENCE_PATH, SEEDS, generate, generate_with_phase3_switches_off,
)

pytestmark = pytest.mark.skipif(not REFERENCE_PATH.exists(), reason="reference file not generated")
CHECKED = SEEDS if os.environ.get("PHASE2_REFERENCE_ALL") else (0, 7, 29)


@pytest.fixture(scope="module")
def reference():
    return json.loads(REFERENCE_PATH.read_text())


def test_reference_covers_seeds_0_to_29_for_every_config(reference):
    for name in CONFIGS:
        assert sorted(map(int, reference[name])) == list(range(30))


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("seed", CHECKED)
def test_run_reproduces_the_frozen_reference(reference, name, seed):
    assert generate(seed, name) == reference[name][str(seed)]


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("seed", SEEDS)
def test_phase3_switches_off_preserves_current_phase2_run(name, seed):
    # Compare the Phase 3 route against the current Phase 2 implementation.
    # The separate frozen-reference test above reports any H1 fixture drift.
    assert generate_with_phase3_switches_off(seed, name) == generate(seed, name)
