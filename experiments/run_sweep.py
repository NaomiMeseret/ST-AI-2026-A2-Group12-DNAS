"""Run one method/budget/seed sweep, or print its plan without loading data.

Example:
    python -m experiments.run_sweep --benchmark nasbench301 --method nsga2 \
        --budget 100 --seeds 0 1 --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time

from src.representation import make_rngs
from src.runlog import write_evaluation_sidecar


def _parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("nasbench201", "nasbench301", "evoxbench"), required=True)
    parser.add_argument("--method", choices=("nsga2", "random_search", "rea", "moead", "zc_rank", "nsga_net_lite"), required=True)
    parser.add_argument("--dataset", choices=("cifar10", "cifar100", "ImageNet16-120"), default="cifar10")
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/sweeps"))
    parser.add_argument("--benchmark-file", type=Path, default=Path("data/NAS-Bench-201-v1_1-096897.pth"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--run-label", help="configuration label inserted below the method output directory")
    parser.add_argument("--tournament", type=int, help="REA tournament size override")
    parser.add_argument("--neighbourhood", type=int, help="MOEA/D neighbourhood size override")
    parser.add_argument("--pc", type=float, help="MOEA/D crossover probability override")
    parser.add_argument("--selected-configurations", type=Path,
                        help="apply the saved REA/MOEA-D tuning selection")
    return parser


def _validate(benchmark, method, budget, seeds, dataset="cifar10"):
    if budget not in (100, 1000, 5000):
        raise ValueError("budget must be one of 100, 1000, or 5000")
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
                        for seed in seeds):
        raise ValueError("seeds must be non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not contain duplicates")
    if method == "moead" and benchmark != "nasbench201":
        raise ValueError("MOEA/D is currently supported only for NAS-Bench-201")
    if method == "zc_rank" and benchmark != "nasbench201":
        raise ValueError("ZC-Rank requires a matching NAS-Bench-201 score table")
    if benchmark != "nasbench201" and dataset != "cifar10":
        raise ValueError(f"{benchmark} currently supports only the CIFAR-10 task")


def build_config(benchmark, method, budget, seed, dataset="cifar10", *,
                 tournament=None, neighbourhood=None, pc=None, run_label=None):
    """Build and validate one concrete method config without loading data."""
    _validate(benchmark, method, budget, [seed], dataset)
    default_pm = {"nasbench201": 1 / 6, "nasbench301": 1 / 8, "evoxbench": 1 / 5}[benchmark]
    mu = min(40, budget)
    lam = min(40, budget)
    max_generations = max(24, math.ceil((budget - mu) / lam))
    config = {
        "seed": seed,
        "benchmark": benchmark, "dataset": dataset,
        "budget_unit": "canonical_class" if benchmark == "nasbench201" else "encoding",
        "variant": {"nsga2": "main", "nsga_net_lite": "main"}.get(method, method),
        "mu": mu, "lam": lam, "n_weights": mu, "neighbourhood": min(5, mu),
        "max_generations": max_generations, "max_unique": budget,
        "max_proposals": max(10_000, budget * 10), "pc": 0.9, "pm": default_pm,
        "mutation_enabled": True, "genotype_aware_selection": False,
        "repair_enabled": benchmark == "nasbench201", "cache_enabled": True,
    }
    if method == "rea" and tournament is not None:
        config["tournament"] = tournament
    if method == "moead":
        if neighbourhood is not None:
            config["neighbourhood"] = neighbourhood
        if pc is not None:
            config["pc"] = pc
    if run_label is not None:
        config["run_label"] = run_label
    if method == "zc_rank":
        config["n_scored"] = 10_000 if budget == 5000 else 5_000

    if method in ("nsga2", "nsga_net_lite"):
        from src.search import _validated_config
        _validated_config(config)
    elif method == "random_search":
        from src.baselines.common import validated_baseline_config
        validated_baseline_config(config, "random_search")
    elif method == "rea":
        from src.baselines.common import validated_baseline_config
        validated_baseline_config(config, "rea", extra={"tournament": 10})
    elif method == "moead":
        from src.baselines.moead import validated_config
        validated_config(config)
    else:
        from src.baselines.common import validated_baseline_config
        validated_baseline_config(config, "zc_rank", extra={"n_scored": config["n_scored"]})
    return config


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.selected_configurations is not None:
        if args.method not in ("rea", "moead"):
            raise ValueError("--selected-configurations is only valid for REA or MOEA/D")
        selected = json.loads(args.selected_configurations.read_text(encoding="utf-8"))
        choice = selected.get(args.method, {})
        if choice.get("status") != "complete":
            raise ValueError(f"no complete selected tuning configuration for {args.method}")
        if args.method == "rea":
            args.tournament = int(choice["tournament"])
        else:
            args.neighbourhood = int(choice["neighbourhood"])
            args.pc = float(choice["pc"])
    _validate(args.benchmark, args.method, args.budget, args.seeds, args.dataset)
    if args.run_label is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_label):
        raise ValueError("run-label may contain only letters, digits, underscore, and hyphen")
    if args.method != "rea" and args.tournament is not None:
        raise ValueError("--tournament is only valid for REA")
    if args.method != "moead" and (args.neighbourhood is not None or args.pc is not None):
        raise ValueError("--neighbourhood and --pc are only valid for MOEA/D")
    if args.method == "rea" and args.tournament is not None and args.tournament < 1:
        raise ValueError("REA tournament must be positive")
    if args.method == "moead" and args.neighbourhood is not None and not 2 <= args.neighbourhood <= 40:
        raise ValueError("MOEA/D neighbourhood must be between 2 and 40")
    if args.pc is not None and not 0 <= args.pc <= 1:
        raise ValueError("MOEA/D pc must be in [0, 1]")
    plan = {"benchmark": args.benchmark, "method": args.method, "budget": args.budget,
            "dataset": args.dataset, "seeds": args.seeds, "output": str(args.output),
            "run_label": args.run_label,
            "runs": [build_config(args.benchmark, args.method, args.budget, seed, args.dataset,
                                  tournament=args.tournament, neighbourhood=args.neighbourhood, pc=args.pc,
                                  run_label=args.run_label)
                     for seed in args.seeds]}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    # Preflight every artifact before benchmark construction or run startup.
    # A sweep must never replace a completed log, sidecar, or partial run.
    for seed in args.seeds:
        method_dir = args.output / args.benchmark / args.dataset / args.method
        if args.run_label:
            method_dir /= args.run_label
        target = method_dir / f"budget_{args.budget}" / f"seed_{seed:02d}.jsonl"
        sidecar = target.with_name(target.stem + ".evals.jsonl")
        for artifact in (target, target.with_name(target.name + ".part"), sidecar):
            if artifact.exists():
                raise FileExistsError(f"refusing to overwrite existing run artifact: {artifact}")

    if args.benchmark == "nasbench201":
        from src.benchmarks.spec import nb201_spec
        from src.benchmark import Evaluator
        spec = nb201_spec()
    elif args.benchmark == "nasbench301":
        if args.model_dir is None:
            raise SystemExit("NAS-Bench-301 runs require --model-dir")
        from src.benchmarks.spec import nb301_spec
        spec = nb301_spec()
    else:
        from src.benchmarks.evoxbench.config import PROJECT_FLOPS_UNIT, VALIDATION_ERROR_UNIT
        if "verify" in PROJECT_FLOPS_UNIT.lower() or "verify" in VALIDATION_ERROR_UNIT.lower():
            raise SystemExit("EvoXBench runtime is marked unverified; confirm package/data/objective units before real runs")
        from src.benchmarks.spec import evoxbench_spec
        spec = evoxbench_spec()

    for seed in args.seeds:
        config = build_config(args.benchmark, args.method, args.budget, seed, args.dataset,
                              tournament=args.tournament, neighbourhood=args.neighbourhood, pc=args.pc,
                              run_label=args.run_label)
        if args.benchmark == "nasbench201":
            dataset_name = {"cifar10": "cifar10-valid", "cifar100": "cifar100",
                            "ImageNet16-120": "ImageNet16-120"}[args.dataset]
            evaluator = Evaluator(benchmark_path=args.benchmark_file, dataset=dataset_name,
                                  cache_enabled=True)
        elif args.benchmark == "nasbench301":
            from src.benchmarks.nasbench301 import NB301Evaluator
            evaluator = NB301Evaluator(model_dir=args.model_dir, cache_enabled=True)
        else:
            from src.benchmarks.evoxbench import EvoXEvaluator
            evaluator = EvoXEvaluator(cache_enabled=True)

        from src.archive import ClassBudgetWrapper
        mode = "class" if spec.class_hash_verified else "encoding"
        evaluator = ClassBudgetWrapper(
            evaluator, args.budget, mode=mode, spec=spec,
            max_raw_proposals=config["max_proposals"], cache_enabled=True,
        )
        logger = None
        method_dir = args.output / args.benchmark / args.dataset / args.method
        if args.run_label:
            method_dir /= args.run_label
        target = method_dir / f"budget_{args.budget}" / f"seed_{seed:02d}.jsonl"
        complete = False
        try:
            from experiments.run_nsga2 import JsonlLogger
            logger = JsonlLogger(target)
            rngs = make_rngs(seed)
            started = time.perf_counter()
            if args.method == "nsga2":
                from src.search import run_nsga2
                result = run_nsga2(config, evaluator, rngs, logger, spec=spec)
            elif args.method == "nsga_net_lite":
                from src.search import run_nsga_net_lite
                result = run_nsga_net_lite(config, evaluator, rngs, logger, spec=spec)
            elif args.method == "random_search":
                from src.baselines.common import class_budget_adapter
                from src.baselines.random_search import run_random_search
                config["variant"] = "random_search"
                evaluator = class_budget_adapter(evaluator, config, spec=spec)
                result = run_random_search(config, evaluator, rngs, logger, spec=spec)
            elif args.method == "rea":
                from src.baselines.common import class_budget_adapter
                from src.baselines.regularized_evolution import run_regularized_evolution
                config["variant"] = "rea"
                evaluator = class_budget_adapter(evaluator, config, spec=spec)
                result = run_regularized_evolution(config, evaluator, rngs, logger, spec=spec)
            elif args.method == "moead":
                from src.baselines.moead import run_moead
                config["variant"] = "moead"
                result = run_moead(config, evaluator, rngs, logger, spec=spec)
            else:
                from src.benchmark.zc_scores import load_zc_scores
                from src.baselines.zc_rank import run_zc_rank
                config["variant"] = "zc_rank"
                scores = load_zc_scores(args.dataset, "nwot")
                result = run_zc_rank(config, evaluator, rngs, logger, scores, spec=spec)
            logger.log({"runner_runtime_seconds": time.perf_counter() - started})
            write_evaluation_sidecar(target.with_name(target.stem + ".evals.jsonl"), result["history"])
            complete = True
        finally:
            if logger is not None:
                logger.close(complete)
        print(f"seed={seed} unique={result['achieved_unique']} calls={result['n_calls']} stopped_by={result['stopped_by']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
