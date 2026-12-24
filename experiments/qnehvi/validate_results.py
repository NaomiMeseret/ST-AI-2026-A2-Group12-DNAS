"""Validate saved NAS-Bench-101 qNEHVI results against matched NSGA-II runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.metrics import hv_fraction, non_dominated
from src.algorithms.qnehvi.adapters.nasbench101 import NASBench101Adapter
from src.algorithms.qnehvi.initialization import load_initial_observations
from src.algorithms.qnehvi.optimizer import _record_digest


def validate(root, baseline_root, initial_root, exact_front, *, seeds=range(30), budget=1000):
    root, baseline_root, initial_root = map(Path, (root, baseline_root, initial_root))
    artifact = json.loads(Path(exact_front).read_text())
    bounds = artifact["normalization"]["bounds"]
    expected_bounds = [[bounds["f1_min"], bounds["f2_min"]], [bounds["f1_max"], bounds["f2_max"]]]
    adapter = NASBench101Adapter(None)
    checked = []
    for seed in seeds:
        folder = root / f"seed_{seed:02d}"
        result = json.loads((folder / "result.json").read_text())
        checkpoint = json.loads((folder / "checkpoint.json").read_text())
        if (result.get("status") != "complete" or checkpoint.get("status") != "complete"
                or result.get("seed") != seed or result.get("benchmark") != "nasbench101"
                or result.get("dataset") != "cifar10" or result.get("algorithm") != "qNEHVI"
                or checkpoint.get("seed") != seed or checkpoint.get("counters") != result.get("counters")):
            raise ValueError(f"seed {seed}: incomplete or incompatible result/checkpoint")
        if result.get("objective_definition") != ["validation_error", "FLOPs"]:
            raise ValueError(f"seed {seed}: incorrect objective order")
        if result.get("reference_point") != [1.1, 1.1] or not np.array_equal(result["normalization_bounds"], expected_bounds):
            raise ValueError(f"seed {seed}: inconsistent normalization or reference")
        if result.get("execution_metadata", {}).get("mode") != "real" or result.get("run_metadata", {}).get("test_accuracy_used") is not False:
            raise ValueError(f"seed {seed}: missing real-run or validation-only provenance")
        rows = result["records"]
        if len(rows) != budget or result["counters"]["n_unique"] != budget or checkpoint["records"] != rows:
            raise ValueError(f"seed {seed}: budget or checkpoint record mismatch")
        keys = set()
        for row in rows:
            candidate = adapter.deserialize(row["architecture"])
            key = adapter.key(candidate)
            if (not adapter.valid(candidate) or key != row["key"] or key in keys
                    or row.get("digest") != _record_digest(row)):
                raise ValueError(f"seed {seed}: invalid, duplicate, or altered architecture record")
            keys.add(key)
        values = np.asarray([[r["f1"], r["f2"]] for r in rows], dtype=float)
        if (not np.isfinite(values).all() or np.any(values < np.asarray(expected_bounds)[0] - 1e-10)
                or np.any(values > np.asarray(expected_bounds)[1] + 1e-10)):
            raise ValueError(f"seed {seed}: invalid objectives")
        initial, initial_values = load_initial_observations(initial_root / f"seed_{seed:02d}.json", adapter,
                                                            expected_seed=seed, bounds=expected_bounds)
        if len(initial) != 40 or [adapter.key(c) for c in initial] != [r["key"] for r in rows[:40]]:
            raise ValueError(f"seed {seed}: initial architecture mismatch")
        if not np.allclose(initial_values, values[:40], rtol=0, atol=1e-10):
            raise ValueError(f"seed {seed}: initial objective mismatch")
        baseline = json.loads((baseline_root / "raw" / f"seed_{seed:02d}.json").read_text())
        if (baseline.get("status") != "complete" or baseline.get("seed") != seed
                or baseline.get("benchmark") != "nasbench101" or baseline.get("dataset") != "cifar10"):
            raise ValueError(f"seed {seed}: invalid NSGA-II baseline")
        baseline_by_key = {r["canonical_hash"]: r for r in baseline["evaluations"]}
        for candidate, objective in zip(initial, initial_values):
            row = baseline_by_key.get(adapter.key(candidate))
            if row is None or not np.allclose([row["f1"], row["f2"]], objective, rtol=0, atol=1e-10):
                raise ValueError(f"seed {seed}: baseline initial objective mismatch")
        front_vectors = {tuple(v) for v in non_dominated(values)}
        expected_front_keys = {r["key"] for r in rows if (r["f1"], r["f2"]) in front_vectors}
        if {r["key"] for r in result["pareto_front"]} != expected_front_keys:
            raise ValueError(f"seed {seed}: incorrect Pareto set")
        hv = hv_fraction(values, artifact["exact_front"], bounds)
        history = result["hypervolume_history"]
        if not history or history[-1]["n_unique"] != budget:
            raise ValueError(f"seed {seed}: incomplete hypervolume history")
        from analysis.metrics import hypervolume_2d, scale
        if not np.isclose(history[-1]["hypervolume"], hypervolume_2d(scale(values, bounds)), rtol=1e-9, atol=1e-12):
            raise ValueError(f"seed {seed}: hypervolume mismatch")
        checked.append({"seed": seed, "n_unique": len(rows), "hv_fraction": float(hv)})
    return {"status": "validated", "n_seeds": len(checked), "n_unique_total": sum(r["n_unique"] for r in checked), "runs": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--initial-root", type=Path, required=True)
    parser.add_argument("--exact-front", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = validate(args.root, args.baseline_root, args.initial_root, args.exact_front)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"Validated {report['n_seeds']} seeds, {report['n_unique_total']} unique evaluations")


if __name__ == "__main__":
    main()
