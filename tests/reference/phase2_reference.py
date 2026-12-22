"""Frozen Phase 2 reference trajectories (Phase 3, step 0).

Run once, on the code tagged `phase2-final`, BEFORE any Phase 3 change:

    python -m tests.reference.phase2_reference            # writes phase2_reference.json

Phase 3 tests (A2, A4) regenerate the same runs with hashing and CDP switched
off and require the same output: same per-generation populations, same order of
evaluated architectures, same counters, and the same final state of every
random stream (so no extra random numbers are drawn).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from src.representation import make_rngs
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger

REFERENCE_PATH = Path(__file__).with_name("phase2_reference.json")
SEEDS = tuple(range(30))
BASE = dict(mu=40, lam=40, max_generations=24, max_unique=1000, max_proposals=10000,
            pc=0.9, pm=1 / 6, mutation_enabled=True)
CONFIGS = {
    "repair": dict(variant="main", repair_enabled=True),
    "no_repair": dict(variant="no_repair", repair_enabled=False),
}


def _state_hash(generator) -> str:
    return hashlib.sha256(json.dumps(generator.bit_generator.state, sort_keys=True).encode()).hexdigest()[:16]


def generate(seed: int, config_name: str) -> dict:
    cfg = {**BASE, **CONFIGS[config_name], "seed": seed}
    rngs, logger, evaluator = make_rngs(seed), ListLogger(), CountingEvaluator()
    final = run_nsga2(cfg, evaluator, rngs, logger)
    generations = [r for r in logger.records if "generation" in r]
    return {
        "initial_population_hash": logger.records[0]["initial_population_hash"],
        "populations": [g["population"] for g in generations],
        "evaluated": final["history"]["index"],
        "counters": {k: final[k] for k in (
            "achieved_unique", "total_proposals", "n_calls", "n_invalid", "n_infeasible",
            "n_repaired", "n_repair_failed", "n_duplicates", "stopped_by")},
        "rng_state_hashes": {n: _state_hash(getattr(rngs, n))
                             for n in ("init", "variation", "selection", "repair")},
    }


def generate_with_phase3_switches_off(seed: int, config_name: str) -> dict:
    """Regenerate the reference through the Phase 3 entry point with switches off."""
    cfg = {**BASE, **CONFIGS[config_name], "seed": seed,
           "hash_dedup": False, "class_wrapper": False, "cdp_enabled": False}
    rngs, logger, evaluator = make_rngs(seed), ListLogger(), CountingEvaluator()
    final = run_nsga2(cfg, evaluator, rngs, logger)
    generations = [r for r in logger.records if "generation" in r]
    return {
        "initial_population_hash": logger.records[0]["initial_population_hash"],
        "populations": [g["population"] for g in generations],
        "evaluated": final["history"]["index"],
        "counters": {k: final[k] for k in (
            "achieved_unique", "total_proposals", "n_calls", "n_invalid", "n_infeasible",
            "n_repaired", "n_repair_failed", "n_duplicates", "stopped_by")},
        "rng_state_hashes": {n: _state_hash(getattr(rngs, n))
                             for n in ("init", "variation", "selection", "repair")},
    }


def main() -> None:
    data = {name: {str(s): generate(s, name) for s in SEEDS} for name in CONFIGS}
    REFERENCE_PATH.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {REFERENCE_PATH} ({REFERENCE_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
