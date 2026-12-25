"""Adapter for the existing NAS-Bench-301 surrogate evaluator."""
from __future__ import annotations

import numpy as np

from src.benchmarks.nasbench301.encoding import as_arch
from src.benchmarks.nasbench301.operators import random_architecture
from src.benchmarks.nasbench301.validity import is_valid


class NASBench301Adapter:
    benchmark = "nasbench301"
    dataset = "cifar10"

    def __init__(self, evaluator):
        self.evaluator = evaluator

    @property
    def run_metadata(self):
        return {"validation_accuracy_source": "NAS-Bench-301 surrogate-predicted validation accuracy",
                "flops_source": "project-calculated FLOPs", "test_accuracy_used": False,
                "evaluator_metadata": getattr(self.evaluator, "run_metadata", None)}

    def key(self, candidate):
        return ",".join(map(str, as_arch(candidate)))

    def feature(self, candidate):
        a = np.asarray(as_arch(candidate), dtype=float)
        # Inputs range by node; operation codes are in [0,6]. Scale each gene group
        # to keep the GP's Euclidean geometry interpretable.
        for node in range(8):
            base = (node // 4) * 16 + (node % 4) * 4
            a[base] /= max(1, node % 4 + 1)
            a[base + 2] /= max(1, node % 4 + 1)
            a[base + 1] /= 6.0
            a[base + 3] /= 6.0
        return a

    def serialize(self, candidate):
        return list(as_arch(candidate))

    def deserialize(self, value):
        return as_arch(value)

    def valid(self, candidate):
        return is_valid(candidate)

    def generate_candidates(self, rng, n):
        return [random_architecture(rng) for _ in range(n)]

    def evaluate(self, candidate):
        return self.evaluator.evaluate(candidate)

    def reset_run_state(self):
        reset = getattr(self.evaluator, "reset_run_state", None)
        if callable(reset):
            reset()
            return
        for name in ("_cache", "_info", "_evaluated"):
            value = getattr(self.evaluator, name, None)
            if value is not None: value.clear()
        if hasattr(self.evaluator, "_n_calls"): self.evaluator._n_calls = 0
        if hasattr(self.evaluator, "_n_cache_hits"): self.evaluator._n_cache_hits = 0
        if hasattr(self.evaluator, "calls"): self.evaluator.calls = 0

