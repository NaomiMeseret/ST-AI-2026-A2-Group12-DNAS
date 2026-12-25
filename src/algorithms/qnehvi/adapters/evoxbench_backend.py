"""Deterministic validation-only access to EvoXBench 1.0.5's NATS records.

The official NATS evaluator's true_eval=True reads test accuracy. Its False
path samples validation repeats. Read the same validation records and average
them explicitly for a deterministic search objective.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import math
import os
from pathlib import Path
import sys

import numpy as np


class EvoXValidationBackend:
    def __init__(self, database_path, data_path):
        database, data = Path(database_path).resolve(), Path(data_path).resolve()
        if not (database / "db.sqlite3").is_file() or not data.is_dir():
            raise FileNotFoundError(f"EvoXBench requires {database / 'db.sqlite3'} and {data}")
        if importlib.metadata.version("evoxbench") != "1.0.5":
            raise RuntimeError("EvoXBench 1.0.5 is required")
        # Configure Django in this worker process without writing a global config.
        os.environ["EVOXBENCH_DATA"] = str(database)
        os.environ["EVOXBENCH_MODEL"] = str(data)
        os.environ["DJANGO_SETTINGS_MODULE"] = "ORM.settings"
        os.environ["DJANGO_ALLOW_ASYNC_UNSAFE"] = "true"
        package = importlib.util.find_spec("evoxbench")
        if package is None or package.origin is None:
            raise ImportError("EvoXBench 1.0.5 is not installed")
        sys.path.insert(0, str(Path(package.origin).parent / "database"))
        sys.path.insert(0, str(database))
        import django
        django.setup()
        from evoxbench.benchmarks.nats import NATSBenchSearchSpace, NATSBenchResult
        from src.benchmarks.evoxbench.config import ARCH_CHOICES
        self.space = NATSBenchSearchSpace()
        if self.space.n_var != 5 or tuple(self.space.allowed_channels) != ARCH_CHOICES:
            raise ValueError("EvoXBench NATS encoding differs from the project encoding")
        self.records = NATSBenchResult.objects

    @staticmethod
    def _objectives(record):
        trials = record.cifar10_valid["hp90"]
        if not trials:
            raise ValueError(f"No validation trials for {record.phenotype}")
        accuracy = float(np.mean([trial["valid-accuracy"] for trial in trials]))
        cost = record.cost["cifar10"]["hp90"]
        values = (1.0 - accuracy / 100.0, float(cost["params"]), float(cost["flops"]))
        if not all(math.isfinite(v) for v in values) or not 0 <= values[0] <= 1 or values[2] <= 0:
            raise ValueError(f"Invalid NATS validation or cost record: {record.phenotype}")
        return values

    def evaluate(self, widths, true_eval=False):
        if true_eval:
            raise ValueError("test accuracy is forbidden in qNEHVI search")
        result = []
        for row in np.asarray(widths):
            phenotype = ":".join(str(int(v)) for v in row)
            # Round-trip through the official search-space mapping.
            genes = self.space._encode(phenotype)
            if self.space._decode(genes) != phenotype:
                raise ValueError(f"Invalid NATS phenotype: {phenotype}")
            record = self.records.get(phenotype=phenotype)
            result.append(self._objectives(record))
        return np.asarray(result, dtype=float)

    def reference(self):
        """Build bounds and the exact front from the complete NATS size space."""
        from src.benchmarks.evoxbench.encoding import SPACE_SIZE, from_index
        from src.benchmarks.evoxbench.decoding import decode

        rows = []
        for start in range(0, SPACE_SIZE, 256):
            indices = range(start, min(start + 256, SPACE_SIZE))
            names = [":".join(map(str, decode(from_index(i)))) for i in indices]
            records = {r.phenotype: r for r in self.records.filter(phenotype__in=names)}
            if set(records) != set(names):
                raise ValueError("Incomplete NATS database; cannot calculate exact bounds")
            for i, name in zip(indices, names):
                f1, _, f2 = self._objectives(records[name])
                rows.append({"index": i, "encoding": list(from_index(i)), "f1": f1, "f2": f2})
        values = np.array([[r["f1"], r["f2"]] for r in rows])
        order = np.lexsort((values[:, 1], values[:, 0]))
        front, best = [], float("inf")
        for i in order:
            f1, f2 = values[i]
            if f2 < best:
                front.append(rows[i])
                best = f2
        return {"benchmark": "evoxbench", "dataset": "C-10/MOP3", "evaluated_encodings": SPACE_SIZE,
                "objective_definition": ["validation_error", "FLOPs"], "fidelity": 90,
                "source": "EvoXBench 1.0.5 NATS database; mean cifar10_valid hp90 validation",
                "normalization_bounds": {"f1_min": float(values[:, 0].min()), "f1_max": float(values[:, 0].max()),
                                         "f2_min": float(values[:, 1].min()), "f2_max": float(values[:, 1].max())},
                "exact_front": front}


def make_evox_evaluator(config):
    from src.benchmarks.evoxbench.evaluator import EvoXEvaluator
    backend = EvoXValidationBackend(config["database_path"], config["data_path"])
    return EvoXEvaluator(benchmark=backend, database_path=config["database_path"],
                         data_path=config["data_path"], true_eval=False, flops_divisor=1.0)
