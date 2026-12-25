"""Run the NB301 NSGA-II configs without mapping DARTS encodings to NB201 indices."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmarks.nasbench301 import (  # noqa: E402
    DEFAULT_FLOPS, FlopsConfig, NB301Evaluator, crossover, initial_population, mutate,
)
from src.benchmarks.nasbench301.surrogate import OfficialSurrogate  # noqa: E402
from src.representation import make_rngs  # noqa: E402
from src.selection.environmental_selection import environmental_selection  # noqa: E402
from src.selection.non_dominated_sort import fast_non_dominated_sort  # noqa: E402
from src.selection.parent_selection import tournament_select  # noqa: E402
from src.selection.ranking import rank_and_crowding  # noqa: E402


class JsonlLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("x", encoding="utf-8")

    def log(self, record):
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.stream.flush()

    def close(self):
        self.stream.close()


def run_seed(config: dict, seed: int, model_dir: str | None, output: Path, *, surrogate=None) -> dict:
    cfg = dict(config)
    cfg["seed"] = int(seed)
    mu, lam = int(cfg["mu"]), int(cfg["lam"])
    if cfg.get("benchmark", "nasbench301") != "nasbench301":
        raise ValueError("this runner only accepts benchmark='nasbench301'")
    if cfg.get("surrogate", "xgb_v1.0") != "xgb_v1.0":
        raise ValueError("this runner only accepts the official xgb_v1.0 surrogate")
    if cfg.get("variant", "main") != "main":
        raise ValueError("this runner currently supports variant='main'")
    if mu < 2 or lam < 1 or int(cfg["max_unique"]) < mu:
        raise ValueError("mu must be >= 2, lam >= 1, and max_unique >= mu")
    if cfg.get("genotype_aware_selection", False):
        raise ValueError("NB301 uses exact encoding identity; genotype-aware NB201 selection is unsupported")
    if cfg.get("repair_enabled", False):
        raise ValueError("NB301 operators generate valid encodings; set repair_enabled to false")
    if not cfg.get("cache_enabled", True):
        raise ValueError("NB301 experiment configs currently require cache_enabled=true")

    rngs = make_rngs(seed)
    flops_values = {**asdict(DEFAULT_FLOPS), **cfg.get("flops", {})}
    evaluator = NB301Evaluator(
        surrogate=surrogate, model_dir=model_dir, cache_enabled=True,
        flops_config=FlopsConfig(**flops_values),
    )
    logger = JsonlLogger(output)
    history = []
    try:
        logger.log({"record_type": "header", "seed": seed, "config": cfg,
                    "run_metadata": evaluator.run_metadata})
        population = initial_population(rngs.init, mu)
        objectives = np.asarray([evaluator.evaluate(row) for row in population], dtype=float)
        history.extend({"encoding": list(map(int, row)), "f1": float(f[0]), "f2": float(f[1])}
                       for row, f in zip(population, objectives))

        def generation_record(generation, proposals):
            fronts = fast_non_dominated_sort(objectives)
            first = fronts[0] if fronts else []
            return {"record_type": "generation", "generation": generation,
                    "n_unique": evaluator.n_unique(), "n_calls": evaluator.n_calls(),
                    "n_proposals": proposals,
                    "population": [list(map(int, row)) for row in population],
                    "population_F": objectives.tolist(),
                    "front": [int(i) for i in first],
                    "front_F": objectives[first].tolist() if len(first) else []}

        logger.log(generation_record(0, mu))
        proposals = mu
        generations = 0
        stopped_by = "max_generations"
        while generations < int(cfg["max_generations"]):
            if evaluator.n_unique() >= int(cfg["max_unique"]):
                stopped_by = "max_unique"
                break
            if proposals >= int(cfg["max_proposals"]):
                stopped_by = "max_proposals"
                break
            rank, crowd = rank_and_crowding(objectives)
            parents = tournament_select(rank, crowd, lam, rngs.selection)
            children = []
            while len(children) < lam and proposals < int(cfg["max_proposals"]):
                for k in range(0, len(parents), 2):
                    p1 = population[parents[k]]
                    p2 = population[parents[(k + 1) % len(parents)]]
                    for child in crossover(p1, p2, rngs.variation, pc=float(cfg["pc"])):
                        child = mutate(child, rngs.variation, pm=float(cfg["pm"]),
                                       enabled=bool(cfg["mutation_enabled"]))
                        proposals += 1
                        key = tuple(map(int, child))
                        if evaluator.is_cached(key):
                            continue
                        fit = evaluator.evaluate(key)
                        history.append({"encoding": list(key), "f1": float(fit[0]), "f2": float(fit[1])})
                        children.append((key, fit))
                        # Enforce max_unique exactly. Previously the runner could
                        # evaluate the rest of a lambda-sized batch and overshoot
                        # small budgets (for example, 100 became 114–120).
                        if evaluator.n_unique() >= int(cfg["max_unique"]):
                            stopped_by = "max_unique"
                            break
                        if len(children) >= lam or proposals >= int(cfg["max_proposals"]):
                            break
                    if (len(children) >= lam or proposals >= int(cfg["max_proposals"])
                            or evaluator.n_unique() >= int(cfg["max_unique"])):
                        break
                if evaluator.n_unique() >= int(cfg["max_unique"]):
                    stopped_by = "max_unique"
                    break
            if children:
                child_pop = np.asarray([item[0] for item in children], dtype=np.int64)
                child_obj = np.asarray([item[1] for item in children], dtype=float)
                combined_pop = np.vstack((population, child_pop))
                combined_obj = np.vstack((objectives, child_obj))
                survivors = environmental_selection(combined_obj, mu)
                population, objectives = combined_pop[survivors], combined_obj[survivors]
            generations += 1
            logger.log(generation_record(generations, proposals))
            if stopped_by == "max_unique":
                break
        result = {"record_type": "final", "seed": seed,
                  "achieved_unique": evaluator.n_unique(), "n_calls": evaluator.n_calls(),
                  "generations_completed": generations, "total_proposals": proposals,
                  "stopped_by": stopped_by, "history": history}
        logger.log(result)
        return result
    finally:
        logger.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--seed", type=int, action="append", help="override config seeds; repeat as needed")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seeds = args.seed or config.get("seeds") or [config["seed"]]
    output_dir = args.output_dir or Path(config["output_dir"])
    # Load the large official bundle once, then reset evaluator accounting per seed.
    surrogate = OfficialSurrogate(args.model_dir)
    for seed in seeds:
        path = output_dir / f"seed_{int(seed):02d}.jsonl"
        result = run_seed(config, int(seed), args.model_dir, path, surrogate=surrogate)
        print(f"seed={seed} unique={result['achieved_unique']} stopped_by={result['stopped_by']} log={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())