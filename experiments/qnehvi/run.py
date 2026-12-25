"""Run a configured qNEHVI experiment (mock or real)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from src.algorithms.qnehvi import QNEHVIConfig, run_qnehvi
from src.algorithms.qnehvi.adapters.nasbench101 import NASBench101Adapter
from src.algorithms.qnehvi.adapters.nasbench201 import NASBench201Adapter
from src.algorithms.qnehvi.adapters.nasbench301 import NASBench301Adapter
from src.algorithms.qnehvi.adapters.evoxbench import EvoXBenchAdapter
from src.benchmarks.nasbench101.evaluator import Evaluator101
from src.benchmark.evaluator import Evaluator as NB201Evaluator
from src.benchmarks.nasbench301.evaluator import NB301Evaluator
from src.benchmarks.evoxbench.evaluator import EvoXEvaluator
from src.benchmarks.evoxbench.config import DEFAULT_DATABASE_PATH, DEFAULT_DATA_PATH
from src.algorithms.qnehvi.adapters.worker import BenchmarkWorker


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    try:
        temp.write_text(json.dumps(data, indent=2))
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


class MockEvaluator:
    """Explicit mock-only evaluator; never used by a real configuration."""
    def __init__(self, scale=1.0): self.scale, self.calls = scale, 0
    def evaluate(self, x):
        self.calls += 1
        try:
            values = np.asarray(x, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            values = np.frombuffer(hashlib.sha256(repr(x).encode()).digest(), dtype=np.uint8).astype(float)
        return float((values.mean() % 0.8) * self.scale), float((values.var() + 0.1) * self.scale)


class MockEvoXBenchmark:
    """Mock-only three-column backend for the existing EvoX evaluator."""
    def evaluate(self, widths, true_eval=False):
        widths = np.asarray(widths, dtype=float)
        return np.column_stack((widths.mean(axis=1) / 100, widths.sum(axis=1),
                                1 + widths.sum(axis=1) / 4))


def _adapter(config, mock):
    benchmark, dataset = config["benchmark"], config["dataset"]
    if mock:
        # Mock adapters still use each benchmark's real architecture representation.
        if benchmark == "nasbench101":
            from src.benchmarks.nasbench101.operators import initialize
            ev = MockEvaluator()
            return NASBench101Adapter(ev), lambda rng, n: initialize(rng, n), ev
        if benchmark == "nasbench201":
            ev = MockEvaluator()
            adapter = NASBench201Adapter(ev, dataset)
            return adapter, lambda rng, n: adapter.generate_candidates(rng, n), ev
        if benchmark == "nasbench301":
            ev = MockEvaluator()
            adapter = NASBench301Adapter(ev)
            return adapter, lambda rng, n: adapter.generate_candidates(rng, n), ev
        if benchmark == "evoxbench":
            ev = EvoXEvaluator(benchmark=MockEvoXBenchmark(), flops_divisor=10.0)
            adapter = EvoXBenchAdapter(ev)
            return adapter, lambda rng, n: adapter.generate_candidates(rng, n), ev
        raise ValueError(f"unsupported mock benchmark: {benchmark}")
    if benchmark == "nasbench101":
        ev = Evaluator101(config["dataset_path"], network=config["network"])
        return NASBench101Adapter(ev), None, ev
    if benchmark == "nasbench201":
        ev = NB201Evaluator(benchmark_path=config["dataset_path"], dataset=dataset)
        return NASBench201Adapter(ev, dataset), None, ev
    if benchmark == "nasbench301":
        worker_python = os.environ.get("NASBENCH301_PYTHON")
        ev = BenchmarkWorker(worker_python, benchmark, {"model_dir": config.get("model_dir")}) if worker_python else NB301Evaluator(model_dir=config.get("model_dir"))
        return NASBench301Adapter(ev), None, ev
    if benchmark == "evoxbench":
        options = {"database_path": str(config.get("database_path", DEFAULT_DATABASE_PATH)),
                   "data_path": str(config.get("data_path", DEFAULT_DATA_PATH))}
        worker_python = os.environ.get("EVOXBENCH_PYTHON")
        if not worker_python:
            raise ValueError("EVOXBENCH_PYTHON must point to the isolated EvoXBench environment; use the workflow command")
        ev = BenchmarkWorker(worker_python, benchmark, options)
        return EvoXBenchAdapter(ev), None, ev
    raise ValueError(f"unsupported benchmark: {benchmark}")


def _package_versions():
    result = {}
    for name in ("numpy", "torch", "botorch", "gpytorch", "linear_operator"):
        try: result[name] = version(name)
        except PackageNotFoundError: result[name] = "NR"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mock", action="store_true", help="Use mock objectives, separate from real outputs")
    parser.add_argument("--seed", type=int, help="Run one seed instead of the configured seed list")
    parser.add_argument("--budget", type=int, help="Override the configured unique-evaluation budget")
    parser.add_argument("--resume", action="store_true", help="Resume an existing seed checkpoint")
    parser.add_argument("--legacy-initial-count", type=int,
                        help="Verify and migrate a legacy checkpoint without RNG state using this initial count")
    parser.add_argument("--run-dir", type=Path, help="Existing timestamped run directory (required with --resume)")
    parser.add_argument("--exact-front", type=Path, help="Override the config's verified exact-front artifact")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.exact_front is not None:
        config["exact_front_path"] = str(args.exact_front)
    if config.get("mode") == "real" and args.mock:
        raise ValueError("--mock cannot be combined with a real configuration")
    if config.get("mode") == "mock" and not args.mock:
        raise ValueError("mock configuration requires --mock")
    bounds_value = config.get("mock_bounds" if args.mock else "normalization_bounds")
    if bounds_value is None and config.get("exact_front_path"):
        front = json.loads(Path(config["exact_front_path"]).read_text())
        if config["benchmark"] == "nasbench101":
            raw = front["normalization"]["bounds"]
        else:
            raw = front["normalization_bounds"]
        bounds_value = [[raw["f1_min"], raw["f2_min"]], [raw["f1_max"], raw["f2_max"]]]
    bounds = np.asarray(bounds_value, dtype=float)
    if bounds.shape != (2, 2):
        raise ValueError("configuration must provide verified normalization_bounds (or mock_bounds)")
    adapter_init_start = time.perf_counter()
    adapter, _, evaluator = _adapter(config, args.mock)
    adapter_initialization_seconds = time.perf_counter() - adapter_init_start
    seeds = [args.seed] if args.seed is not None else config["seeds"]
    budget = args.budget if args.budget is not None else config["budget"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.resume and args.run_dir is None:
        parser.error("--resume requires --run-dir pointing at the original run directory")
    root = args.run_dir or (Path(config["output_root"]) / ("mock" if args.mock else "real") / stamp)
    root.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = root / "manifest.json"
    config_hash = hashlib.sha256(json.dumps({**config, "budget": budget}, sort_keys=True).encode()).hexdigest()
    if args.resume:
        if not manifest_path.is_file():
            raise ValueError("resume requires the original experiment manifest")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("config_sha256") != config_hash or manifest.get("mode") != ("mock" if args.mock else "real"):
            raise ValueError("resume configuration differs from the experiment manifest")
    else:
        manifest = {"benchmark": adapter.benchmark, "dataset": adapter.dataset,
                    "algorithm": "qNEHVI", "mode": "mock" if args.mock else "real",
                    "config": config, "config_sha256": config_hash, "seeds": seeds,
                    "budget": budget, "objective_names": ["validation_error", "FLOPs"],
                    "objective_directions": ["min", "min"], "normalization_bounds": bounds.tolist(),
                    "reference_point": [1.1, 1.1], "started_utc": datetime.now(timezone.utc).isoformat()}
    manifest.update(status="running", ended_utc=None)
    _atomic_json(manifest_path, manifest)
    summary = {"benchmark": adapter.benchmark, "dataset": adapter.dataset,
               "mode": "mock" if args.mock else "real", "runs": []}
    summary_path = root / "summary.json"
    if args.resume and summary_path.is_file():
        previous_summary = json.loads(summary_path.read_text())
        for field in ("benchmark", "dataset", "mode"):
            if previous_summary.get(field) != summary[field]:
                raise ValueError(f"existing summary has incompatible {field}")
        summary["runs"] = previous_summary.get("runs", [])
    runs_by_seed = {int(row["seed"]): row for row in summary["runs"]}
    for seed in seeds:
        reset = getattr(adapter, "reset_run_state", None)
        if callable(reset):
            reset()
        run_config = QNEHVIConfig(seed=int(seed), budget=int(budget), **config.get("optimizer", {}))
        seed_dir = root / f"seed_{seed:02d}"
        checkpoint_path = seed_dir / "checkpoint.json"
        result_path = seed_dir / "result.json"
        resume_seed = bool(args.resume and checkpoint_path.is_file())
        if args.resume and seed_dir.exists() and not resume_seed and result_path.exists():
            raise ValueError(f"seed {seed} has a result but no checkpoint; refusing to overwrite it")
        if resume_seed:
            checkpoint = json.loads(checkpoint_path.read_text())
            if checkpoint.get("status") == "complete" and result_path.is_file():
                existing_result = json.loads(result_path.read_text())
                if existing_result.get("status") != "complete" or existing_result.get("seed") != int(seed):
                    raise ValueError(f"seed {seed} has an invalid completed result")
                runs_by_seed[int(seed)] = {"seed": int(seed), "status": "complete",
                    "result": str(result_path), "checkpoint": str(checkpoint_path),
                    "counters": existing_result["counters"], "runtime": existing_result["runtime"]}
                summary["runs"] = [runs_by_seed[s] for s in sorted(runs_by_seed)]
                _atomic_json(summary_path, summary)
                continue
        candidates = objectives = None
        initial_calls = 0
        initial_evaluation_seconds = 0.0
        initial_path = None if resume_seed else config.get("initial_observations", {}).get(str(seed))
        if initial_path is None and not resume_seed and config.get("initial_observations_template"):
            initial_path = config["initial_observations_template"]
        if initial_path and not resume_seed:
            initial_path = str(initial_path).format(seed=int(seed), seed02=f"{int(seed):02d}")
        if resume_seed:
            pass
        elif initial_path:
            if not Path(initial_path).is_file():
                raise FileNotFoundError(f"configured initial observations are missing: {initial_path}")
            from src.algorithms.qnehvi.initialization import load_initial_observations
            candidates, objectives = load_initial_observations(initial_path, adapter, expected_seed=int(seed), bounds=bounds)
            initial_payload = json.loads(Path(initial_path).read_text())
            if initial_payload.get("algorithm") == "qNEHVI":
                if (initial_payload.get("status") != "complete"
                        or initial_payload.get("benchmark") != adapter.benchmark
                        or initial_payload.get("dataset") != adapter.dataset):
                    raise ValueError("qNEHVI initial result is incomplete or belongs to another benchmark")
                initial_calls = int(initial_payload.get("counters", {}).get("n_calls", -1))
                initial_evaluation_seconds = float(initial_payload.get("runtime", {}).get(
                    "benchmark_evaluation_seconds", float("nan")))
                if initial_calls < 0 or not np.isfinite(initial_evaluation_seconds) or initial_evaluation_seconds < 0:
                    raise ValueError("qNEHVI initial result has invalid evaluation accounting")
        elif not resume_seed:
            # Real configs should point at the matching NSGA-II initial-observation
            # export when available. This fallback evaluates a fresh 40-record seed.
            init_rng = np.random.default_rng(int(seed))
            initial_size = min(config.get("initial_count", 4 if args.mock else 40), budget)
            if initial_size < 2:
                raise ValueError("qNEHVI needs at least two initial observations")
            candidates = []
            keys = set()
            for _ in range(10):
                for candidate in adapter.generate_candidates(init_rng, initial_size):
                    key = adapter.key(candidate)
                    if adapter.valid(candidate) and key not in keys:
                        candidates.append(candidate)
                        keys.add(key)
                        if len(candidates) == initial_size:
                            break
                if len(candidates) == initial_size:
                    break
            if len(candidates) != initial_size:
                raise ValueError("could not generate enough distinct valid initial architectures")
            initial_eval_start = time.perf_counter()
            objectives = np.asarray([adapter.evaluate(candidate) for candidate in candidates], dtype=float)
            initial_evaluation_seconds = time.perf_counter() - initial_eval_start
            initial_calls = len(candidates)
        try: commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except (OSError, subprocess.CalledProcessError): commit = "NR"
        result = run_qnehvi(adapter, run_config, bounds, initial_candidates=candidates,
                            initial_objectives=objectives, initial_n_calls=initial_calls,
                            initial_evaluation_seconds=initial_evaluation_seconds,
                            run_dir=seed_dir, resume=resume_seed,
                            legacy_initial_count=args.legacy_initial_count if resume_seed else None,
                            execution_metadata={"mode": "mock" if args.mock else "real",
                                "git_commit": commit, "python": platform.python_version(),
                                "benchmark_api_initialization_seconds": adapter_initialization_seconds,
                                "packages": _package_versions(), "config_path": str(args.config)})
        runs_by_seed[int(seed)] = {"seed": int(seed), "status": result.status,
                                "result": result.output, "checkpoint": result.checkpoint,
                                "counters": result.counters, "runtime": result.runtime}
        summary["runs"] = [runs_by_seed[s] for s in sorted(runs_by_seed)]
        _atomic_json(summary_path, summary)
    print(root)
    manifest.update(status="complete", ended_utc=datetime.now(timezone.utc).isoformat())
    _atomic_json(manifest_path, manifest)
    return root


if __name__ == "__main__":
    main()
