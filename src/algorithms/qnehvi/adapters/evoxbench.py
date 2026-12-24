"""qNEHVI adapter for the project's EvoXBench C-10/MOP3 implementation."""
from __future__ import annotations

import numpy as np

from src.benchmarks.evoxbench.config import ARCH_CHOICES
from src.benchmarks.evoxbench.encoding import as_arch, to_index
from src.benchmarks.evoxbench.operators import random_architecture
from src.benchmarks.evoxbench.validity import is_valid


class EvoXBenchAdapter:
    benchmark = "evoxbench"
    dataset = "C-10/MOP3"

    def __init__(self, evaluator):
        self.evaluator = evaluator

    @property
    def run_metadata(self):
        return {"validation_accuracy_source": "EvoXBench NATS cifar10_valid hp90, mean of validation repeats",
                "flops_source": "EvoXBench NATS cost cifar10 hp90", "test_accuracy_used": False,
                "fidelity": 90, "objective_directions": ["min", "min"],
                "objective_variant": "prediction error and FLOPs; parameters excluded",
                "evaluator_metadata": {k: v for k, v in self.evaluator.run_metadata.items()
                                       if k in ("benchmark_version", "database_path", "data_path", "true_eval")}}

    def key(self, candidate): return str(to_index(candidate))
    def feature(self, candidate):
        return np.eye(len(ARCH_CHOICES), dtype=float)[np.asarray(as_arch(candidate))].reshape(-1)
    def serialize(self, candidate): return list(as_arch(candidate))
    def deserialize(self, value): return as_arch(value)
    def valid(self, candidate): return is_valid(candidate)
    def generate_candidates(self, rng, n): return [random_architecture(rng) for _ in range(n)]
    def evaluate(self, candidate): return self.evaluator.evaluate(candidate)

    def reset_run_state(self):
        reset = getattr(self.evaluator, "reset_run_state", None)
        if callable(reset):
            reset()
            return
        for name in ("_cache", "_objectives", "_raw", "_evaluated"):
            getattr(self.evaluator, name).clear()
        self.evaluator._n_calls = 0
