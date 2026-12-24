"""Validation-only NAS-Bench-101 evaluation."""
from math import isfinite
from statistics import mean

from .api import load_api
from .flops import network_flops
from .hashing import canonical_hash
from .validity import prune


class Evaluator101:
    def __init__(self, path=None, *, api=None, model_spec=None, network=None):
        if api is None:
            api, model_spec = load_api(path)
        if model_spec is None:
            raise ValueError("model_spec factory required for injected API")
        self.api, self.model_spec = api, model_spec
        self.environment = getattr(api, "environment", {})
        self.network = dict(network or {})
        self.metadata = {}
        self.calls = 0

    def evaluate(self, graph):
        graph = prune(graph)
        key = canonical_hash(graph)
        if key in self.metadata:
            return self.metadata[key]["objectives"]
        spec = self.model_spec(matrix=__import__("numpy").asarray(graph.matrix), ops=list(graph.ops))
        if not self.api.is_valid(spec):
            raise ValueError("Official API rejected the architecture")
        self.calls += 1
        fixed, computed = self.api.get_metrics_from_spec(spec)
        records = computed.get(108, [])
        accuracies = [float(r["final_validation_accuracy"]) for r in records
                      if "final_validation_accuracy" in r]
        if not accuracies or len(accuracies) != len(records) or any(
            not isfinite(v) or not 0 <= v <= 1 for v in accuracies
        ):
            raise ValueError("Missing or invalid 108-epoch validation repeats")
        accuracy = mean(accuracies)
        flops = network_flops(graph, **self.network)
        objectives = (1 - accuracy, flops)
        self.metadata[key] = {
            "canonical_hash": key, "benchmark": "nasbench101", "dataset": "cifar10",
            "epochs": 108, "validation_accuracies": accuracies,
            "mean_validation_accuracy": accuracy, "n_trials": len(accuracies),
            "validation_error": objectives[0], "flops": flops,
            "trainable_parameters": fixed.get("trainable_parameters"),
            "source": "official validation records; calculated network FLOPs",
            "objectives": objectives,
        }
        return objectives

    def is_cached(self, graph):
        return canonical_hash(graph) in self.metadata

    def n_unique(self):
        return len(self.metadata)

    def n_calls(self):
        return self.calls

    def n_trials(self, graph):
        return self.metadata[canonical_hash(graph)]["n_trials"]
