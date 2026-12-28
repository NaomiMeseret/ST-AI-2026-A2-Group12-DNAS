"""Run graph-space RS, REA or MOEA/D with the official NAS-Bench-101 evaluator."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time
import uuid

from experiments.nasbench101.run import Logger, dependency_versions, sha256_file
from src.archive import ClassBudgetWrapper
from src.baselines import run_moead, run_random_search, run_regularized_evolution
from src.benchmarks.nasbench101.evaluator import Evaluator101
from src.benchmarks.nasbench101.operators import Space
from src.benchmarks.nasbench101.reporting import write_json
from src.representation import make_rngs

DEFAULT_REFERENCE = Path("results/nasbench101/exhaustive/20261224T135342Z-71ace395/exact_reference_front.json")
METHODS = {"rs": ("RS", run_random_search, "random_search"),
           "rea": ("REA", run_regularized_evolution, "rea"),
           "moead": ("MOEA/D", run_moead, "moead")}


def load_reference(path):
    reference = json.loads(Path(path).read_text())
    if "normalization_bounds" not in reference:
        reference["normalization_bounds"] = reference["normalization"]["bounds"]
    if not reference.get("exact_front") or not reference["normalization_bounds"]:
        raise ValueError("Reference needs exact_front and normalization bounds")
    return reference


def run_directory(output, method, run_name=None):
    if run_name is not None and not re.fullmatch(r"[A-Za-z][A-Za-z_-]*", run_name):
        raise ValueError("run name must start with a letter and contain only letters, hyphens or underscores")
    name = run_name or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    return Path(output) / method / name


def execute(config, evaluator, output, method, reference, *, run_name=None):
    """Run a single method with a fresh archive and evaluator cache per seed."""
    label, search, variant = METHODS[method]
    root = run_directory(output, method, run_name)
    root.mkdir(parents=True, exist_ok=False)
    (root / "raw").mkdir()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "NR"
    method_settings = ({"n_weights": config["optimization"]["mu"], "neighbourhood": min(5, config["optimization"]["mu"]),
                        "decomposition": "Tchebycheff", "weight_floor": 1e-6} if method == "moead" else
                       {"tournament": 10} if method == "rea" else {})
    saved_config = config
    if method == "moead":
        saved_config = {**config, "optimization": {**config["optimization"], "variant": variant,
                        "budget_unit": "canonical_class", **method_settings}}
    write_json(root / "experiment_metadata.json", {
        "experiment_id": root.name, "benchmark": "nasbench101", "dataset": "cifar10",
        "epochs": 108, "algorithm": label, "config": saved_config, "reference": reference,
        "dataset_checksum": sha256_file(config["dataset_path"]),
        "worker_environment": getattr(evaluator, "environment", {}), "git_commit": commit,
        "method_settings": method_settings,
        "dependencies": dependency_versions(), "objectives": ["mean validation error", "calculated network FLOPs"],
    })
    for seed in config["seeds"]:
        evaluator.metadata.clear()
        evaluator.calls = 0
        cfg = {**config["optimization"], "seed": seed, "variant": variant, "budget_unit": "canonical_class"}
        if method == "rea":
            cfg["tournament"] = 10
        elif method == "moead":
            cfg.update(n_weights=method_settings["n_weights"], neighbourhood=method_settings["neighbourhood"],
                       decomposition=method_settings["decomposition"])
        space = Space()
        wrapped = ClassBudgetWrapper(evaluator, cfg["max_unique"], space=space,
                                     max_raw_proposals=cfg["max_proposals"])
        logger, start = Logger(), time.perf_counter()
        result, error = {}, None
        try:
            result = search(cfg, wrapped, make_rngs(seed), logger, space=space)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        evaluations = [{"canonical_hash": e.key, "graph": e.architecture.as_dict(),
                        "f1": e.objectives[0], "f2": e.objectives[1],
                        "metadata": evaluator.metadata[e.key]} for e in wrapped.entries]
        complete = error is None and wrapped.n_unique() == cfg["max_unique"]
        raw = {"seed": seed, "benchmark": "nasbench101", "dataset": "cifar10", "algorithm": label,
               "config": cfg, "status": "complete" if complete else "failed" if error else "incomplete",
               "error": error, "stopped_by": result.get("stopped_by", "error"),
               "runtime_seconds": time.perf_counter() - start, "total_proposals": result.get("total_proposals", wrapped.raw_proposals),
               "evaluations": evaluations, "counters": wrapped.counters(), "run_records": logger.records}
        write_json(root / "raw" / f"seed_{seed:02d}.json", raw)
        print(f"{label} seed {seed}: {raw['status']} ({len(evaluations)} unique)", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/nasbench101/nsga2_repair.json"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=Path("results/nasbench101/baselines"))
    parser.add_argument("--run-name", help="Descriptive output directory name; refuses to overwrite an existing run")
    parser.add_argument("--smoke", action="store_true", help="Run seed 0 with 10 unique classes")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.dataset:
        config["dataset_path"] = str(args.dataset)
    if args.smoke:
        config["seeds"] = [0]
        config["optimization"].update(mu=5, max_unique=10, max_proposals=1000)
    target = run_directory(args.output, args.method, args.run_name) if args.run_name else None
    if target is not None and target.exists():
        parser.error(f"output directory already exists: {target}")
    # Check the reference before initializing the potentially large official API.
    load_reference(args.reference)
    evaluator = Evaluator101(config["dataset_path"], network=config["network"])
    print(execute(config, evaluator, args.output, args.method, str(args.reference), run_name=args.run_name))


if __name__ == "__main__":
    main()
