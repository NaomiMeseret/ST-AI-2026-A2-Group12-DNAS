"""Evaluator double that follows the contract in docs/interfaces.md (Section 4)."""
from src.representation import is_valid, to_index


class CountingEvaluator:
    """Deterministic evaluator with n_calls() and a cache switch.

    cache_enabled=True : a repeated architecture is answered from the cache and
                         is NOT a new benchmark call.
    cache_enabled=False: every evaluate() is a benchmark call.
    n_unique() counts distinct architectures in both modes.
    """

    def __init__(self, cache_enabled=True):
        self.cache_enabled = cache_enabled
        self._values = {}
        self._calls = 0
        self.evaluated = []          # every architecture passed to evaluate(), in order

    def evaluate(self, architecture):
        if not is_valid(architecture):
            raise ValueError(f"invalid architecture: {architecture!r}")
        arch = tuple(int(c) for c in architecture)
        self.evaluated.append(arch)
        if arch not in self._values:
            index = to_index(arch)
            self._values[arch] = ((index * 7919 % 15625) / 15625.0,
                                  (index * 104729 % 15625) / 15625.0)
            self._calls += 1
        elif not self.cache_enabled:
            self._calls += 1
        return self._values[arch]

    def is_cached(self, architecture):
        return self.cache_enabled and tuple(int(c) for c in architecture) in self._values

    def n_unique(self):
        return len(self._values)

    def n_calls(self):
        return self._calls

    def n_trials(self, architecture):
        if tuple(int(c) for c in architecture) not in self._values:
            raise KeyError(architecture)
        return 1
