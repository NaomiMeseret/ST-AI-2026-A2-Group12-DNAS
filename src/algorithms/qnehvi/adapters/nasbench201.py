"""Adapter for the existing three-dataset NAS-Bench-201 evaluator."""
from __future__ import annotations

import numpy as np

from src.representation import as_arch


class NASBench201Adapter:
    benchmark = "nasbench201"

    def __init__(self, evaluator, dataset):
        if dataset not in {"cifar10-valid", "cifar100", "ImageNet16-120"}:
            raise ValueError("unsupported NAS-Bench-201 dataset")
        self.evaluator, self.dataset = evaluator, dataset

    @property
    def run_metadata(self):
        return {"validation_accuracy_source": "NAS-Bench-201 API x-valid, hp=12, is_random=False",
                "flops_source": "get_compute_costs(dataset)['flops']", "test_accuracy_used": False}

    def key(self, candidate):
        return ",".join(map(str, as_arch(candidate)))

    def feature(self, candidate):
        codes = np.asarray(as_arch(candidate), dtype=int)
        return np.eye(5, dtype=float)[codes].reshape(-1)

    def serialize(self, candidate):
        return list(as_arch(candidate))

    def deserialize(self, value):
        return as_arch(value)

    def valid(self, candidate):
        try:
            as_arch(candidate)
            return True
        except (TypeError, ValueError):
            return False

    def generate_candidates(self, rng, n):
        found = {}
        while len(found) < n:
            batch = rng.integers(0, 5, size=(max(32, n), 6))
            for row in batch:
                candidate = tuple(int(v) for v in row)
                found.setdefault(self.key(candidate), candidate)
                if len(found) == n:
                    break
        return list(found.values())

    def evaluate(self, candidate):
        return self.evaluator.evaluate(candidate)

    def reset_run_state(self):
        # Reuse the already-loaded NAS-Bench API while isolating per-seed caches
        # and accounting. These are evaluator-owned structures, not shared results.
        for name in ("_cache", "_evaluated", "_trials"):
            value = getattr(self.evaluator, name, None)
            if value is not None: value.clear()
        if hasattr(self.evaluator, "_n_calls"): self.evaluator._n_calls = 0
        if hasattr(self.evaluator, "calls"): self.evaluator.calls = 0

