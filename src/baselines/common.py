"""Config checks and log records shared by the baselines."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.representation import population_hash, population_to_indices
from src.proposal import validate_cache_mode
from src.runlog import revision

BASELINE_DEFAULTS = {
    "mu": 40,                  # shared initial population size for NSGA-II, REA, and MOEA/D
    "max_unique": 1000,        # budget: unique evaluations (calls when the cache is off)
    "max_proposals": 10000,    # safeguard shared by every method
    "pm": 1 / 6,
    "repair_enabled": True,
    "cache_enabled": True,
    "mutation_enabled": True,
}


def validated_baseline_config(config: Mapping, variant: str, extra: dict | None = None) -> dict:
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    values = {**BASELINE_DEFAULTS, **(extra or {}), **config}
    seed = values.get("seed")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("config must include a non-negative integer seed")
    if values.get("variant", variant) != variant:
        raise ValueError(f"variant must be {variant!r}")
    values["variant"] = variant
    for name in ("mu", "max_unique", "max_proposals") + tuple(k for k in (extra or {}) if k != "pm"):
        v = values[name]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{name} must be a positive integer")
        values[name] = int(v)
    if values["max_unique"] < values["mu"] or values["max_proposals"] < values["mu"]:
        raise ValueError("max_unique and max_proposals must be at least mu")
    pm = values["pm"]
    if isinstance(pm, (bool, np.bool_)) or not isinstance(pm, (int, float, np.integer, np.floating)) \
            or not np.isfinite(pm) or not 0 <= pm <= 1:
        raise ValueError("pm must be a number in [0, 1]")
    values["pm"] = float(pm)
    for flag in ("repair_enabled", "cache_enabled", "mutation_enabled"):
        if not isinstance(values[flag], (bool, np.bool_)):
            raise ValueError(f"{flag} must be a boolean")
        values[flag] = bool(values[flag])
    return values


def check_interfaces(cfg: dict, evaluator, rngs, logger) -> None:
    if not all(hasattr(evaluator, n) for n in ("evaluate", "is_cached", "n_unique", "n_trials")):
        raise TypeError("evaluator does not implement the required interface")
    validate_cache_mode(evaluator, cfg["cache_enabled"])
    if not cfg["cache_enabled"] and not callable(getattr(evaluator, "n_calls", None)):
        raise TypeError("cache-off runs need an evaluator with n_calls()")
    if evaluator.n_unique() != 0:
        raise ValueError("a run requires an evaluator with no prior evaluations")
    if not all(hasattr(rngs, n) for n in ("init", "variation", "selection")):
        raise TypeError("rngs must provide init, variation, and selection generators")
    if cfg["repair_enabled"] and getattr(rngs, "repair", None) is None:
        raise TypeError("repair_enabled requires rngs.repair (use make_rngs)")
    if not callable(getattr(logger, "log", None)):
        raise TypeError("logger must provide log(record_dict)")


def class_budget_adapter(evaluator, config: Mapping, *, spec=None, space=None):
    """Put a Phase 3 baseline evaluator behind the shared class archive.

    Baseline proposal and selection rules stay in their runners. This adapter
    only enforces the common class-level lookup budget and raw-proposal cap.
    """
    from src.archive import ClassBudgetWrapper

    cache_enabled = config.get("cache_enabled", BASELINE_DEFAULTS["cache_enabled"])
    if not cache_enabled:
        raise ValueError("class-budget baseline adapters require cache_enabled=True")
    budget = config.get("max_unique", BASELINE_DEFAULTS["max_unique"])
    max_raw = config.get("max_proposals", BASELINE_DEFAULTS["max_proposals"])

    mode = "class" if spec is None or spec.class_hash_verified else "encoding"
    if isinstance(evaluator, ClassBudgetWrapper):
        if (evaluator.mode != mode or evaluator.budget != budget
                or evaluator.max_raw != max_raw or (space is not None and evaluator.space is not space)):
            raise ValueError("supplied class wrapper mode/budget/raw cap does not match config")
        return evaluator
    return ClassBudgetWrapper(
        evaluator, int(budget), mode=mode, max_raw_proposals=int(max_raw), spec=spec, space=space
    )


def phase3_class_budget(config: Mapping) -> bool:
    """Opt in to Phase 3 accounting; legacy configs retain their old rules."""
    return config.get("budget_unit") == "canonical_class"


def evaluated_architecture(evaluator, arch):
    """Return the actual lookup identity when a class wrapper is in use."""
    lookup = getattr(evaluator, "lookup_architecture", None)
    return lookup(arch) if callable(lookup) else arch


def archive_log_fields(evaluator) -> dict:
    """Return and validate wrapper counters when a baseline uses the archive."""
    counters = getattr(evaluator, "counters", None)
    if not callable(counters):
        return {}
    check = getattr(evaluator, "check_identities", None)
    if callable(check):
        check()
    return {"archive": counters()}


def header_record(cfg: dict, population: np.ndarray, spec=None, space=None) -> dict:
    rev = revision()
    if space is not None:
        return {"seed": int(cfg["seed"]), "variant": cfg["variant"],
                "config": dict(cfg), "commit": rev, "tested_commit": rev,
                "initial_population": [space.describe(row) for row in population]}
    if spec is not None:
        return {
            "seed": int(cfg["seed"]), "variant": cfg["variant"],
            "benchmark": spec.name, "config": dict(cfg),
            "commit": rev, "tested_commit": rev,
            "initial_population": [list(map(int, row)) for row in population],
        }
    return {
        "seed": int(cfg["seed"]),
        "variant": cfg["variant"],
        "config": dict(cfg),
        "commit": rev,
        "tested_commit": rev,
        "initial_population": [int(i) for i in population_to_indices(population)],
        "initial_population_hash": population_hash(population),
    }
