"""Run NAS-Bench-101 through the shared NSGA-II search."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
import time
import uuid

from src.archive import ClassBudgetWrapper
from src.benchmarks.nasbench101.evaluator import Evaluator101
from src.benchmarks.nasbench101.operators import Space
from src.benchmarks.nasbench101.reporting import build_report, write_json
from src.representation import make_rngs
from src.search import run_nsga2


class Logger:
    def __init__(self):
        self.records = []

    def log(self, record):
        self.records.append(record)


def dependency_versions():
    result = {}
    for name in ("numpy", "tensorflow", "nasbench", "scipy", "matplotlib"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "NR"
    return result


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def execute(config, evaluator, output, *, reference=None):
    root = Path(output) / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    (root / "raw").mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "NR"
    metadata = {
        "experiment_id": root.name, "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark": "nasbench101", "dataset": "cifar10", "epochs": 108,
        "dataset_path": config["dataset_path"],
        "dataset_checksum": sha256_file(config["dataset_path"]),
        "python": platform.python_version(), "dependencies": dependency_versions(),
        "nasbench101_worker_environment": getattr(evaluator, "environment", {}),
        "git_commit": commit, "config": config,
        "objectives": ["mean validation error", "calculated network FLOPs"],
        "flops_convention": config["flops_convention"], "hypervolume_reference": [1.1, 1.1],
        "normalization_reference": reference if reference else "NR",
        "output_locations": ["raw", "processed", "figures", "tables", "report"],
    }
    (root / "report").mkdir()
    write_json(root / "report/experiment_metadata.json", metadata)
    for seed in config["seeds"]:
        # A new per-run cache preserves independent budget accounting.
        evaluator.metadata.clear()
        evaluator.calls = 0
        cfg = {**config["optimization"], "seed": seed}
        wrapped = ClassBudgetWrapper(evaluator, cfg["max_unique"], space=Space())
        logger = Logger()
        started_at = datetime.now(timezone.utc)
        start = time.perf_counter()
        result = {}
        error = None
        try:
            result = run_nsga2(cfg, wrapped, make_rngs(seed), logger, space=Space())
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finished_at = datetime.now(timezone.utc)
        evaluations = []
        for entry in wrapped.entries:
            record = evaluator.metadata[entry.key]
            evaluations.append({"canonical_hash": entry.key, "graph": entry.architecture.as_dict(),
                                "f1": entry.objectives[0], "f2": entry.objectives[1],
                                "metadata": record})
        raw = {
            "seed": seed, "benchmark": "nasbench101", "dataset": "cifar10",
            "algorithm": "NSGA-II-Repair", "config": cfg,
            "status": "failed" if error else "complete", "error": error,
            "started_at_utc": started_at.isoformat(), "finished_at_utc": finished_at.isoformat(),
            "runtime_seconds": time.perf_counter() - start,
            "total_proposals": result.get("total_proposals", wrapped.raw_proposals),
            "stopped_by": result.get("stopped_by", "error" if error else "NR"),
            "evaluations": evaluations, "generation_records": logger.records,
            "counters": wrapped.counters(),
            "proposal_counters": {key: result[key] for key in (
                "n_invalid", "n_infeasible", "n_repaired", "n_repair_failed", "n_duplicates"
            ) if key in result},
        }
        write_json(root / "raw" / f"seed_{seed:02d}.json", raw)
        if error:
            print(f"Seed {seed} failed: {error}")
    build_report(root, reference)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/nasbench101/nsga2_repair.json"))
    parser.add_argument("--dataset", type=Path, help="Override the benchmark file path")
    parser.add_argument("--reference", type=Path, help="Optional JSON with exact_front and normalization_bounds")
    parser.add_argument("--smoke", action="store_true", help="Run one small search")
    parser.add_argument("--check", action="store_true", help="Verify one real lookup and cache")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.dataset:
        config["dataset_path"] = str(args.dataset)
    evaluator = Evaluator101(config["dataset_path"], network=config["network"])
    if args.check or args.smoke:
        from src.benchmarks.nasbench101.operators import initialize
        import numpy as np
        graph = initialize(np.random.default_rng(0), 1)[0]
        first = evaluator.evaluate(graph)
        assert evaluator.evaluate(graph) == first
        print(json.dumps(evaluator.metadata[__import__("src.benchmarks.nasbench101.hashing",
              fromlist=["canonical_hash"]).canonical_hash(graph)], indent=2))
        if args.check:
            return
        evaluator.metadata.clear()
        evaluator.calls = 0
        config["seeds"] = [0]
        config["optimization"].update(mu=5, lam=5, max_unique=10, max_generations=2, max_proposals=100)
    reference = json.loads(args.reference.read_text()) if args.reference else None
    print(execute(config, evaluator, config["output_root"], reference=reference))


if __name__ == "__main__":
    main()
