"""Helpers shared by the project tests."""
import importlib

import pytest
from src.representation import is_valid, to_index


def require(module, *names):
    """Import required names or skip a pytest module while a component is absent."""
    try:
        imported = importlib.import_module(module)
    except ImportError as exc:
        pytest.skip(f"{module} is unavailable ({exc})", allow_module_level=True)
    missing = [name for name in names if not hasattr(imported, name)]
    if missing:
        pytest.skip(
            f"missing from {module}: {', '.join(missing)}",
            allow_module_level=True,
        )
    found = [getattr(imported, name) for name in names]
    return found[0] if len(found) == 1 else found


class ListLogger:
    """Collect search records through the documented logger interface."""

    def __init__(self):
        self.records = []

    def log(self, record_dict):
        self.records.append(record_dict)


class FakeEvaluator:
    """Deterministic evaluator double for search-loop unit tests."""

    def __init__(self):
        self._cache = {}
        self.cache_enabled = True

    def evaluate(self, architecture):
        if not is_valid(architecture):
            raise ValueError(f"invalid architecture: {architecture!r}")
        architecture = tuple(int(code) for code in architecture)
        if architecture not in self._cache:
            index = to_index(architecture)
            self._cache[architecture] = (
                (index * 7919 % 15625) / 15625.0,
                (index * 104729 % 15625) / 15625.0,
            )
        return self._cache[architecture]

    def is_cached(self, architecture):
        return tuple(int(code) for code in architecture) in self._cache

    def n_unique(self):
        return len(self._cache)

    def n_trials(self, architecture):
        if not self.is_cached(architecture):
            raise KeyError(architecture)
        return 1


def make_config(seed=0, variant="main", **overrides):
    if variant not in ("main", "mutation_off"):
        raise ValueError("variant must be 'main' or 'mutation_off'")
    config = {
        "seed": seed,
        "variant": variant,
        "mu": 40,
        "lam": 40,
        "max_generations": 24,
        "max_unique": 1000,
        "max_proposals": 10000,
        "pc": 0.9,
        "pm": 1 / 6,
        "mutation_enabled": variant == "main",
    }
    config.update(overrides)
    return config
