"""Run the fixed MOEA/D baseline for NAS-Bench-301 CIFAR-10."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.nasbench301.run_experiment import JsonlLogger  # noqa: E402
from src.archive import ClassBudgetWrapper  # noqa: E402
from src.baselines.moead import neighbourhoods, scale, tchebycheff, weight_vectors  # noqa: E402
from src.benchmarks.nasbench301 import DEFAULT_FLOPS, FlopsConfig, NB301Evaluator  # noqa: E402
from src.benchmarks.nasbench301.surrogate import OfficialSurrogate  # noqa: E402
from src.benchmarks.spec import nb301_spec  # noqa: E402
from src.representation import make_rngs  # noqa: E402
from src.runlog import EvaluationHistory, revision, write_evaluation_sidecar  # noqa: E402

BUDGET = 1000
SEEDS = tuple(range(30))
N_WEIGHTS = 40
NEIGHBORHOOD = 5
PC = 0.9
MAX_RAW_PROPOSALS = 10_000
MAX_GENERATIONS = 24


def run_seed(seed: int, surrogate, spec, output: Path) -> dict:
    rngs = make_rngs(seed)
    base = NB301Evaluator(
        surrogate=surrogate, cache_enabled=True,
        flops_config=FlopsConfig(**DEFAULT_FLOPS.__dict__),
    )
    wrapper = ClassBudgetWrapper(
        base, BUDGET, mode="encoding", spec=spec,
        max_raw_proposals=MAX_RAW_PROPOSALS, cache_enabled=True,
    )
    started = time.perf_counter()
    weights = weight_vectors(N_WEIGHTS)
    neighbours = neighbourhoods(weights, NEIGHBORHOOD)
    population = [spec.as_arch(row) for row in spec.initial_population(rngs.init, N_WEIGHTS)]
    objectives = np.empty((N_WEIGHTS, 2), dtype=np.float64)
    history = EvaluationHistory(spec)
    for i, arch in enumerate(population):
        lookup = wrapper.request(arch)
        if not lookup.charged:
            raise AssertionError("MOEA/D initial population must be distinct")
        objectives[i] = lookup.record
        history.add(arch, lookup.record)
    ideal, upper = objectives.min(axis=0).copy(), objectives.max(axis=0).copy()

    logger = JsonlLogger(output)
    total_proposals = N_WEIGHTS
    n_duplicates = 0
    replacements = 0
    generations = 0
    try:
        logger.log({
            "record_type": "header", "method": "moead", "seed": seed,
            "config": {
                "benchmark": "nasbench301", "dataset": "cifar10",
                "surrogate": "xgb_v1.0", "budget": BUDGET,
                "budget_unit": "unique_exact_encodings", "n_weights": N_WEIGHTS,
                "neighbourhood": NEIGHBORHOOD, "scalarization": "online_scaled_tchebycheff",
                "pc": PC, "pm": spec.default_pm, "repair_enabled": False,
                "cache_enabled": True, "max_generations": MAX_GENERATIONS,
                "max_raw_proposals": MAX_RAW_PROPOSALS,
            },
            "run_metadata": base.run_metadata, "commit": revision(),
        })

        while wrapper.n_unique() < BUDGET and generations < MAX_GENERATIONS:
            updated = 0
            order = rngs.selection.permutation(N_WEIGHTS)
            for i in order:
                accepted = False
                while not accepted:
                    if wrapper.n_unique() >= BUDGET:
                        break
                    if total_proposals >= MAX_RAW_PROPOSALS:
                        raise RuntimeError("MOEA/D reached the 10,000 raw-proposal safeguard")
                    k, ell = rngs.selection.choice(neighbours[i], size=2, replace=False)
                    child, _ = spec.crossover(
                        population[int(k)], population[int(ell)], rngs.variation, pc=PC,
                    )
                    child = spec.mutate(child, rngs.variation, spec.default_pm, enabled=True)
                    lookup = wrapper.request(child)
                    total_proposals += 1
                    if not lookup.charged:
                        n_duplicates += 1
                        continue

                    child = spec.as_arch(child)
                    value = np.asarray(lookup.record, dtype=np.float64)
                    history.add(child, lookup.record)
                    ideal = np.minimum(ideal, value)
                    upper = np.maximum(upper, value)
                    scaled_child = scale(value, ideal, upper)
                    generation_replacements = 0
                    for j in neighbours[i]:
                        j = int(j)
                        if tchebycheff(scaled_child, weights[j]) <= tchebycheff(
                            scale(objectives[j], ideal, upper), weights[j],
                        ):
                            population[j] = child
                            objectives[j] = value
                            generation_replacements += 1
                    replacements += generation_replacements
                    updated += 1
                    accepted = True
                if wrapper.n_unique() >= BUDGET:
                    break
            if updated != N_WEIGHTS and wrapper.n_unique() < BUDGET:
                raise RuntimeError(
                    f"MOEA/D generation updated {updated}/{N_WEIGHTS} subproblems "
                    "before the budget was reached"
                )
            generations += 1

        runtime = time.perf_counter() - started
        wrapper.check_identities()
        counters = wrapper.counters()
        if not (
            wrapper.n_unique() == wrapper.n_calls() == BUDGET
            and total_proposals == counters["raw_proposals"]
            and counters["raw_proposals"] == counters["unique_evaluations"] + counters["repeated_proposals"]
            and counters["benchmark_calls"] == BUDGET
            and counters["refused_at_budget"] == 0
            and not counters["raw_cap_hit"]
        ):
            raise AssertionError(f"MOEA/D accounting/completion check failed: {counters}")
        result = {
            "record_type": "final", "method": "moead", "seed": seed,
            "achieved_unique": wrapper.n_unique(), "n_calls": wrapper.n_calls(),
            "stopped_by": "max_unique", "total_proposals": total_proposals,
            "n_duplicates": n_duplicates, "n_replacements": replacements,
            "generations_completed": generations, "history": history.as_dict(),
            "archive": counters, "runtime_seconds": runtime,
        }
        logger.log(result)
    finally:
        logger.close()
    write_evaluation_sidecar(output.with_name(f"{output.stem}.evals.jsonl"), history.as_dict())
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path,
                        default=ROOT / "data/nasbench301/nb_models_1.0/xgb_v1.0")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/nasbench301/raw")
    parser.add_argument("--seed", type=int, action="append",
                        help="run selected seed(s), repeat option; defaults to 0-29")
    parser.add_argument("--resume", action="store_true",
                        help="skip completed logs only after validating their accounting")
    args = parser.parse_args(argv)
    seeds = tuple(args.seed) if args.seed else SEEDS
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in SEEDS for s in seeds):
        raise SystemExit("seeds must be distinct integers from 0 through 29")
    output_dir = args.output_root / "moead"
    output_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for seed in seeds:
        target = output_dir / f"seed_{seed:02d}.jsonl"
        sidecar = target.with_name(f"{target.stem}.evals.jsonl")
        part = target.with_name(target.name + ".part")
        if part.exists():
            raise FileExistsError(f"unfinished MOEA/D run needs inspection: {part}")
        if target.exists() or sidecar.exists():
            if not args.resume or not target.is_file() or not sidecar.is_file():
                raise FileExistsError(f"refusing to overwrite existing MOEA/D artifact: {target}")
            records = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
            final = next((row for row in reversed(records) if row.get("record_type") == "final"), None)
            if (final is None or final.get("seed") != seed or final.get("stopped_by") != "max_unique"
                    or final.get("achieved_unique") != BUDGET or final.get("n_calls") != BUDGET
                    or len(sidecar.read_text(encoding="utf-8").splitlines()) != BUDGET):
                raise ValueError(f"existing MOEA/D seed {seed} failed resume validation")
            continue
        pending.append((seed, target))

    surrogate = OfficialSurrogate(args.model_dir)
    spec = nb301_spec()
    for seed, target in pending:
        result = run_seed(seed, surrogate, spec, target)
        print(f"method=moead seed={seed} unique={result['achieved_unique']} "
              f"proposals={result['total_proposals']} stopped_by={result['stopped_by']} log={target}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
