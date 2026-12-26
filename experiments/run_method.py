"""Run any method for every seed of one or more configs (owner: Mahi).

    python -m experiments.run_method --config configs/revision/cifar10/zc_rank.json
    python -m experiments.run_method --config configs/revision/cifar10/*.json --seeds 0 --out results/pilot
Output: <output_dir>/seed_NN.jsonl (a crashed run never gets the final name).
"""
import argparse
import inspect
import json
import time
from pathlib import Path

from nas_201_api import NASBench201API

from experiments.run_nsga2 import (DEFAULT_BENCHMARK, ComponentCheckedLogger,
                                   JsonlLogger, check_existing_component_run,
                                   expected_component, git, guard_component_outputs, nsga2_run_config,
                                   validate_component_config)
from src.benchmark import Evaluator
from src.representation import make_rngs
from src.runlog import read_evaluation_history, write_evaluation_sidecar

BENCH_NAME = {"cifar10": "cifar10-valid", "cifar100": "cifar100",
              "ImageNet16-120": "ImageNet16-120"}
NON_RUN_KEYS = ("seeds", "output_dir", "dataset")
BASELINES = ("random_search", "rea", "moead", "zc_rank")


def make_evaluator(api, dataset, cache_enabled):
    params = inspect.signature(Evaluator.__init__).parameters
    kwargs = {}
    if "dataset" in params:
        kwargs["dataset"] = BENCH_NAME[dataset]
    elif dataset != "cifar10":
        raise SystemExit(f"Evaluator has no 'dataset' argument yet (T4); cannot run {dataset}")
    if "cache_enabled" in params:
        kwargs["cache_enabled"] = cache_enabled
    elif not cache_enabled:
        raise SystemExit("Evaluator has no cache switch yet (T4); cannot run cache-off")
    return Evaluator(api=api, **kwargs)


class DatasetLogger:
    """Adds the dataset name to the first (header) record."""
    def __init__(self, inner, dataset):
        self.inner, self.dataset, self.first = inner, dataset, True
    def log(self, record):
        if self.first:
            record = {**record, "dataset": self.dataset}
            self.first = False
        self.inner.log(record)
    __call__ = log


def run_one(cfg, seed, dataset, api, logger, scores):
    variant = cfg["variant"]
    validate_component_config(cfg)
    if variant not in BASELINES:
        run_cfg = nsga2_run_config(cfg, seed)
    cache = cfg.get("cache_enabled", True)
    evaluator = make_evaluator(api, dataset, cache)
    rngs = make_rngs(seed)
    if variant in BASELINES:
        run_cfg = {k: v for k, v in cfg.items() if k not in NON_RUN_KEYS}
        run_cfg["seed"] = seed
        from src.baselines.common import class_budget_adapter, phase3_class_budget
        if phase3_class_budget(run_cfg) and variant in ("rea", "moead"):
            evaluator = class_budget_adapter(evaluator, run_cfg)
        if variant == "random_search":
            from src.baselines import run_random_search
            from src.baselines.common import class_budget_adapter
            evaluator = class_budget_adapter(evaluator, run_cfg)
            return run_random_search(run_cfg, evaluator, rngs, logger)
        if variant == "rea":
            from src.baselines import run_regularized_evolution
            from src.baselines.common import class_budget_adapter
            evaluator = class_budget_adapter(evaluator, run_cfg)
            return run_regularized_evolution(run_cfg, evaluator, rngs, logger)
        if variant == "zc_rank":
            from src.baselines import run_zc_rank
            return run_zc_rank(run_cfg, evaluator, rngs, logger, scores)
        from src.baselines import run_moead
        from src.baselines.moead_shared import closing_record, shared_process_fn
        from src.proposal import ProposalCounters
        counters = ProposalCounters()
        fn = shared_process_fn(repair_enabled=run_cfg["repair_enabled"],
                               cache_enabled=run_cfg["cache_enabled"],
                               repair_rng=rngs.repair, counters=counters,
                               reuse_cached=phase3_class_budget(run_cfg))
        result = run_moead(run_cfg, evaluator, rngs, logger, process_fn=fn)
        logger.log(closing_record(result, counters, evaluator))
        return result
    from src.search import run_nsga2
    search_logger = ComponentCheckedLogger(logger, run_cfg) if expected_component(run_cfg) else logger
    return run_nsga2(run_cfg, evaluator, rngs, search_logger)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--out", help="parent folder; output goes to <out>/<dataset>/<config name>")
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--phase3-class-budget", action="store_true",
                    help="Use Phase 3 canonical-class accounting for REA or MOEA/D")
    args = ap.parse_args()

    configs = [(Path(path), json.loads(Path(path).read_text())) for path in args.config]
    for path, cfg in configs:
        validate_component_config(cfg, path.stem)
        if args.phase3_class_budget and cfg["variant"] not in ("rea", "moead"):
            ap.error("--phase3-class-budget applies to REA and MOEA/D configs")

    commit, tested = git("rev-parse", "HEAD"), git("rev-parse", "tested^{commit}")
    if git("status", "--porcelain"):
        print("WARNING: uncommitted changes. Runs for the paper must use a clean, tagged commit.")
    print(f"commit={commit} tested_commit={tested}")
    api = None

    for cpath, cfg in configs:
        if args.phase3_class_budget:
            cfg["budget_unit"] = "canonical_class"
        dataset = cfg.get("dataset", "cifar10")
        seeds = args.seeds if args.seeds is not None else cfg["seeds"]
        out_dir = (Path(args.out) / dataset / Path(cpath).stem) if args.out else Path(cfg["output_dir"])
        scores = None
        if cfg["variant"] == "zc_rank":
            from src.benchmark.zc_scores import load_zc_scores
            scores, proxy_used = load_zc_scores(
                dataset, cfg.get("proxy", "nwot"), return_proxy=True
            )
            cfg = {**cfg, "proxy": proxy_used}
        print(f"== {cpath}: dataset={dataset} variant={cfg['variant']} seeds={len(seeds)}")
        for seed in seeds:
            path = out_dir / f"seed_{seed:02d}.jsonl"
            sidecar = path.with_name(f"{path.stem}.evals.jsonl")
            guard_component_outputs(path, cfg, args.overwrite)
            if path.exists() and not args.overwrite:
                check_existing_component_run(path, cfg, seed)
                if not sidecar.exists():
                    try:
                        history = read_evaluation_history(path)
                        write_evaluation_sidecar(sidecar, history)
                    except (OSError, TypeError, ValueError) as exc:
                        print(f"seed {seed:02d}: missing sidecar {sidecar}; "
                              f"cannot regenerate it: {exc}")
                    else:
                        print(f"seed {seed:02d}: regenerated {sidecar} from run history")
                else:
                    print(f"seed {seed:02d}: exists, skipping")
                continue
            if api is None:
                api = NASBench201API(str(args.benchmark), verbose=False)
            logger, ok, t0 = JsonlLogger(path, exclusive=bool(expected_component(cfg))), False, time.time()
            try:
                out = run_one(cfg, seed, dataset, api, DatasetLogger(logger, dataset), scores)
                write_evaluation_sidecar(sidecar, out["history"])
                ok = True
            finally:
                logger.close(ok)
            print(f"seed {seed:02d}: unique={out['achieved_unique']} stopped_by={out['stopped_by']} "
                  f"safeguard_hit={out.get('safeguard_hit', out['stopped_by'] == 'safeguard')} "
                  f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
