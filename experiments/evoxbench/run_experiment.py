"""Run the EvoXBench C-10/MOP3 two-objective NSGA-II configurations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmarks.evoxbench import (  # noqa: E402
    EvoXEvaluator, crossover, initial_population, load_official_benchmark, mutate,
)
from src.benchmarks.evoxbench.config import (  # noqa: E402
    DEFAULT_DATA_PATH, DEFAULT_DATABASE_PATH, FLOPS_DIVISOR, OFFICIAL_FLOPS_UNIT,
)
from src.representation import make_rngs  # noqa: E402
from src.selection.environmental_selection import environmental_selection  # noqa: E402
from src.selection.non_dominated_sort import fast_non_dominated_sort  # noqa: E402
from src.selection.parent_selection import tournament_select  # noqa: E402
from src.selection.ranking import rank_and_crowding  # noqa: E402


class JsonlLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("x", encoding="utf-8")

    def log(self, record: dict) -> None:
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()


def run_seed(config: dict, seed: int, output: Path, *, benchmark,
             flops_divisor: float) -> dict:
    cfg = dict(config, seed=int(seed))
    mu, lam = int(cfg["mu"]), int(cfg["lam"])
    if cfg.get("benchmark") != "evoxbench" or cfg.get("task") != "C-10/MOP3":
        raise ValueError("runner requires benchmark='evoxbench' and task='C-10/MOP3'")
    if mu < 2 or lam < 1 or int(cfg["max_unique"]) < mu:
        raise ValueError("mu must be >= 2, lam >= 1, and max_unique >= mu")
    if cfg.get("genotype_aware_selection", False) or cfg.get("repair_enabled", False):
        raise ValueError("EvoXBench requires genotype-aware selection and repair to be disabled")
    if not cfg.get("cache_enabled", True):
        raise ValueError("experiment configs require cache_enabled=true")
    if "[verify" in OFFICIAL_FLOPS_UNIT:
        raise RuntimeError("verify official FLOPs units and update config.py before running")

    rngs = make_rngs(seed)
    evaluator = EvoXEvaluator(benchmark, cache_enabled=True, flops_divisor=flops_divisor)
    logger = JsonlLogger(output)
    population = initial_population(rngs.init, mu)
    objectives = np.asarray([evaluator.evaluate(row) for row in population], dtype=float)
    history = [
        {"encoding": list(map(int, row)), "f1": float(f[0]), "f2": float(f[1])}
        for row, f in zip(population, objectives)
    ]
    proposals, generations, stopped_by = mu, 0, "max_generations"
    try:
        logger.log({"record_type": "header", "seed": seed, "config": cfg,
                    "run_metadata": evaluator.run_metadata})

        def generation_record(generation: int) -> dict:
            fronts = fast_non_dominated_sort(objectives)
            first = fronts[0] if fronts else []
            return {"record_type": "generation", "generation": generation,
                    "n_unique": evaluator.n_unique(), "n_calls": evaluator.n_calls(),
                    "n_proposals": proposals,
                    "population": population.tolist(), "population_F": objectives.tolist(),
                    "front": [int(i) for i in first],
                    "front_F": objectives[first].tolist() if len(first) else []}

        logger.log(generation_record(0))
        while generations < int(cfg["max_generations"]):
            if evaluator.n_unique() >= int(cfg["max_unique"]):
                stopped_by = "max_unique"
                break
            if proposals >= int(cfg["max_proposals"]):
                stopped_by = "max_proposals"
                break
            rank, crowd = rank_and_crowding(objectives)
            parents = tournament_select(rank, crowd, lam, rngs.selection)
            children: list[tuple[tuple[int, ...], tuple[float, float]]] = []
            exhausted = False
            while len(children) < lam and proposals < int(cfg["max_proposals"]):
                for k in range(0, len(parents), 2):
                    p1, p2 = population[parents[k]], population[parents[(k + 1) % len(parents)]]
                    for child in crossover(p1, p2, rngs.variation, pc=float(cfg["pc"])):
                        child = mutate(child, rngs.variation, pm=float(cfg["pm"]),
                                       enabled=bool(cfg["mutation_enabled"]))
                        proposals += 1
                        key = tuple(map(int, child))
                        if evaluator.is_cached(key):
                            if proposals >= int(cfg["max_proposals"]):
                                exhausted = True
                                break
                            continue
                        fit = evaluator.evaluate(key)
                        history.append({"encoding": list(key), "f1": float(fit[0]), "f2": float(fit[1])})
                        children.append((key, fit))
                        if evaluator.n_unique() >= int(cfg["max_unique"]):
                            stopped_by, exhausted = "max_unique", True
                            break
                        if len(children) >= lam or proposals >= int(cfg["max_proposals"]):
                            exhausted = True
                            break
                    if exhausted:
                        break
                if exhausted:
                    break
            if children:
                child_pop = np.asarray([item[0] for item in children], dtype=np.int64)
                child_obj = np.asarray([item[1] for item in children], dtype=float)
                combined_pop = np.vstack((population, child_pop))
                combined_obj = np.vstack((objectives, child_obj))
                survivors = environmental_selection(combined_obj, mu)
                population, objectives = combined_pop[survivors], combined_obj[survivors]
            generations += 1
            logger.log(generation_record(generations))
            if stopped_by == "max_unique":
                break
        if proposals >= int(cfg["max_proposals"]) and stopped_by == "max_generations":
            stopped_by = "max_proposals"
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
    parser.add_argument("--seed", type=int, action="append", help="override configured seeds")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--factory", default=None)
    parser.add_argument("--flops-divisor", type=float, default=FLOPS_DIVISOR)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seeds = args.seed or config.get("seeds", [config.get("seed", 0)])
    output_dir = args.output_dir or Path(config["output_dir"])
    benchmark = load_official_benchmark(
        args.database or DEFAULT_DATABASE_PATH,
        args.data or DEFAULT_DATA_PATH,
        factory_spec=args.factory,
    )
    for seed in seeds:
        path = output_dir / f"seed_{int(seed):02d}.jsonl"
        result = run_seed(config, int(seed), path, benchmark=benchmark,
                          flops_divisor=args.flops_divisor)
        print(f"seed={seed} unique={result['achieved_unique']} stopped_by={result['stopped_by']} log={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
