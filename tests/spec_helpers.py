"""Shared test helpers (owner: Meklit).

require(): skips a whole test file until the code it tests has been pushed,
so the suite stays green while components are still being written.
FakeEvaluator and RecordingLogger let the search loop be tested without the
NAS-Bench-201 file.
"""
import importlib

import pytest


def require(module, *names):
    """Import names from module; skip the calling test file if any are missing."""
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        pytest.skip(f"{module} not implemented yet ({exc})", allow_module_level=True)
    missing = [n for n in names if not hasattr(mod, n)]
    if missing:
        pytest.skip(f"not implemented yet: {module}.{', '.join(missing)}", allow_module_level=True)
    found = [getattr(mod, n) for n in names]
    return found[0] if len(found) == 1 else found


class FakeEvaluator:
    """Same interface as src.benchmark.Evaluator, with made-up objectives.

    Objectives are a fixed function of the encoding index, so the same
    architecture always gets the same (f1, f2), like the real benchmark.
    """

    def __init__(self, to_index, is_valid):
        self._to_index = to_index
        self._is_valid = is_valid
        self._cache = {}
        self.cache_enabled = True
        self.order = []   # architectures in the order they were first evaluated

    def evaluate(self, x):
        assert self._is_valid(x), f"invalid architecture sent to the evaluator: {x!r}"
        x = tuple(int(v) for v in x)
        if x not in self._cache:
            i = self._to_index(x)
            self._cache[x] = ((i * 7919) % 15625 / 15625.0, (i * 104729) % 15625 / 15625.0)
            self.order.append(x)
        return self._cache[x]

    def is_cached(self, x):
        return tuple(int(v) for v in x) in self._cache

    def n_unique(self):
        return len(self._cache)

    def n_trials(self, x):
        return 1


class RecordingLogger:
    """Accepts any logger method call and stores it, so tests do not depend
    on the logger's exact method names."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def _record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
        return _record
