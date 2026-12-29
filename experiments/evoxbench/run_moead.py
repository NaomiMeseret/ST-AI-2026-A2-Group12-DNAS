"""MOEA/D on EvoXBench C-10/MOP3, adapted from experiments/nasbench301/run_moead.py."""
import argparse, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.run_nsga2 import JsonlLogger
from src.archive import ClassBudgetWrapper
from src.baselines.moead import neighbourhoods, scale, tchebycheff, weight_vectors
from src.benchmarks.evoxbench import EvoXEvaluator
from src.benchmarks.spec import evoxbench_spec
from src.representation import make_rngs
from src.runlog import EvaluationHistory, revision, write_evaluation_sidecar

N_WEIGHTS, NEIGHBOURHOOD, PC, MAX_RAW = 40, 5, 0.9, 10_000


def run_seed(seed, budget, spec, target):
    rngs = make_rngs(seed)
    base = EvoXEvaluator(cache_enabled=True)
    mode = "class" if spec.class_hash_verified else "encoding"
    wrapper = ClassBudgetWrapper(base, budget, mode=mode, spec=spec,
                                 max_raw_proposals=MAX_RAW, cache_enabled=True)
    started = time.perf_counter()
    weights = weight_vectors(N_WEIGHTS)
    neighbours = neighbourhoods(weights, NEIGHBOURHOOD)
    population = [spec.as_arch(r) for r in spec.initial_population(rngs.init, N_WEIGHTS)]
    objectives = np.empty((N_WEIGHTS, 2))
    history = EvaluationHistory(spec)
    for i, arch in enumerate(population):
        lookup = wrapper.request(arch)
        assert lookup.charged, "initial population must be distinct"
        objectives[i] = lookup.record
        history.add(arch, lookup.record)
    ideal, upper = objectives.min(axis=0).copy(), objectives.max(axis=0).copy()
    proposals, duplicates, replacements = N_WEIGHTS, 0, 0
    logger, complete = JsonlLogger(target), False
    try:
        logger.log({"record_type": "header", "method": "moead", "seed": seed,
                    "config": {"benchmark": "evoxbench", "dataset": "cifar10", "budget": budget,
                               "n_weights": N_WEIGHTS, "neighbourhood": NEIGHBOURHOOD,
                               "pc": PC, "pm": spec.default_pm, "max_raw_proposals": MAX_RAW},
                    "commit": revision()})
        while wrapper.n_unique() < budget:
            for i in rngs.selection.permutation(N_WEIGHTS):
                while wrapper.n_unique() < budget:
                    if proposals >= MAX_RAW:
                        raise RuntimeError("MOEA/D reached the raw-proposal safeguard")
                    k, l = rngs.selection.choice(neighbours[i], size=2, replace=False)
                    child, _ = spec.crossover(population[int(k)], population[int(l)],
                                              rngs.variation, pc=PC)
                    child = spec.mutate(child, rngs.variation, spec.default_pm, enabled=True)
                    lookup = wrapper.request(child)
                    proposals += 1
                    if not lookup.charged:
                        duplicates += 1
                        continue
                    child = spec.as_arch(child)
                    value = np.asarray(lookup.record, dtype=float)
                    history.add(child, lookup.record)
                    ideal, upper = np.minimum(ideal, value), np.maximum(upper, value)
                    scaled = scale(value, ideal, upper)
                    for j in neighbours[i]:
                        j = int(j)
                        if tchebycheff(scaled, weights[j]) <= tchebycheff(
                                scale(objectives[j], ideal, upper), weights[j]):
                            population[j], objectives[j] = child, value
                            replacements += 1
                    break
                if wrapper.n_unique() >= budget:
                    break
        wrapper.check_identities()
        assert wrapper.n_unique() == wrapper.n_calls() == budget
        logger.log({"record_type": "final", "method": "moead", "seed": seed,
                    "achieved_unique": wrapper.n_unique(), "n_calls": wrapper.n_calls(),
                    "stopped_by": "max_unique", "total_proposals": proposals,
                    "n_duplicates": duplicates, "n_replacements": replacements,
                    "history": history.as_dict(), "archive": wrapper.counters(),
                    "runtime_seconds": time.perf_counter() - started})
        write_evaluation_sidecar(target.with_name(target.stem + ".evals.jsonl"), history.as_dict())
        complete = True
    finally:
        logger.close(complete)
    print(f"method=moead seed={seed} unique={wrapper.n_unique()} proposals={proposals}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    spec = evoxbench_spec()
    for seed in args.seeds:
        target = args.output / "evoxbench" / "cifar10" / "moead" / f"budget_{args.budget}" / f"seed_{seed:02d}.jsonl"
        if target.exists():
            print(f"skip seed={seed} (already exists)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        run_seed(seed, args.budget, spec, target)


if __name__ == "__main__":
    main()
