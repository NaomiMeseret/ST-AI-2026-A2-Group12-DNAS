"""Run the fixed NAS-Bench-301 RS and REA comparison against existing NSGA-II.

This runner is deliberately scoped to NAS-Bench-301. It uses the official
xgb_v1.0 surrogate, the existing NB301 spec/operators/FLOPs counter, and the
shared exact-encoding budget wrapper. Existing NSGA-II run artifacts are read
only by the analysis step and are never rewritten.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.nasbench301.run_experiment import JsonlLogger  # noqa: E402
from src.archive import ClassBudgetWrapper  # noqa: E402
from src.baselines.regularized_evolution import run_regularized_evolution  # noqa: E402
from src.benchmarks.nasbench301.surrogate import OfficialSurrogate  # noqa: E402
from src.benchmarks.spec import nb301_spec  # noqa: E402
from src.representation import make_rngs  # noqa: E402
from src.runlog import EvaluationHistory, revision, write_evaluation_sidecar  # noqa: E402
from src.benchmarks.nasbench301 import DEFAULT_FLOPS, FlopsConfig, NB301Evaluator  # noqa: E402

BUDGET = 1000
SEEDS = tuple(range(30))
POPULATION = 40
TOURNAMENT = 10
MAX_RAW_PROPOSALS = 10_000


def _run_rs(seed: int, surrogate, spec, output: Path) -> dict:
    """Sample 1,000 distinct encodings uniformly with NB301's population sampler."""
    rngs = make_rngs(seed)
    base = NB301Evaluator(surrogate=surrogate, cache_enabled=True,
                          flops_config=FlopsConfig(**DEFAULT_FLOPS.__dict__))
    wrapper = ClassBudgetWrapper(
        base, BUDGET, mode="encoding", spec=spec,
        max_raw_proposals=MAX_RAW_PROPOSALS, cache_enabled=True,
    )
    samples = spec.initial_population(rngs.variation, BUDGET)
    if len({tuple(map(int, row)) for row in samples}) != BUDGET:
        raise AssertionError("NB301 initial-population sampler returned duplicate RS encodings")
    history = EvaluationHistory(spec)
    started = time.perf_counter()
    logger = JsonlLogger(output)
    try:
        logger.log({
            "record_type": "header", "method": "random_search", "seed": seed,
            "config": {"benchmark": "nasbench301", "surrogate": "xgb_v1.0",
                       "budget": BUDGET, "budget_unit": "unique_exact_encodings",
                       "sampling": "uniform distinct via NB301 initial_population",
                       "population": 0, "repair_enabled": False, "cache_enabled": True},
            "run_metadata": base.run_metadata, "commit": revision(),
        })
        for arch in samples:
            arch = spec.as_arch(arch)
            lookup = wrapper.request(arch)
            history.add(arch, lookup.record)
        runtime = time.perf_counter() - started
        wrapper.check_identities()
        counters = wrapper.counters()
        if not (wrapper.n_unique() == wrapper.n_calls() == BUDGET
                and counters["raw_proposals"] == counters["unique_evaluations"]
                and counters["repeated_proposals"] == 0
                and counters["refused_at_budget"] == 0
                and counters["benchmark_calls"] == BUDGET):
            raise AssertionError(f"RS accounting check failed: {counters}")
        result = {"record_type": "final", "method": "random_search", "seed": seed,
                  "achieved_unique": wrapper.n_unique(), "n_calls": wrapper.n_calls(),
                  "total_proposals": counters["raw_proposals"],
                  "stopped_by": "max_unique", "history": history.as_dict(),
                  "archive": counters, "runtime_seconds": runtime}
        logger.log(result)
    finally:
        logger.close()
    write_evaluation_sidecar(output.with_name(f"{output.stem}.evals.jsonl"), history.as_dict())
    return result


def _run_rea(seed: int, surrogate, spec, output: Path) -> dict:
    rngs = make_rngs(seed)
    base = NB301Evaluator(surrogate=surrogate, cache_enabled=True,
                          flops_config=FlopsConfig(**DEFAULT_FLOPS.__dict__))
    wrapper = ClassBudgetWrapper(
        base, BUDGET, mode="encoding", spec=spec,
        max_raw_proposals=MAX_RAW_PROPOSALS, cache_enabled=True,
    )
    config = {
        "seed": seed, "variant": "rea", "mu": POPULATION,
        "max_unique": BUDGET, "max_proposals": MAX_RAW_PROPOSALS,
        "tournament": TOURNAMENT, "pm": spec.default_pm,
        "mutation_enabled": True, "repair_enabled": False, "cache_enabled": True,
    }
    logger = JsonlLogger(output)
    started = time.perf_counter()
    try:
        result = run_regularized_evolution(config, wrapper, rngs, logger, spec=spec)
        runtime = time.perf_counter() - started
        wrapper.check_identities()
        counters = wrapper.counters()
        if not (result["achieved_unique"] == wrapper.n_unique() == wrapper.n_calls() == BUDGET
                and result["stopped_by"] == "max_unique"
                and result["total_proposals"] == counters["raw_proposals"]
                and counters["raw_proposals"] == counters["unique_evaluations"] + counters["repeated_proposals"]
                and counters["unique_evaluations"] == counters["benchmark_calls"] == BUDGET
                and counters["refused_at_budget"] == 0 and not counters["raw_cap_hit"]):
            raise AssertionError(f"REA accounting/completion check failed: {result}, {counters}")
        logger.log({"record_type": "run_audit", "runtime_seconds": runtime,
                    "archive_counters": counters})
    finally:
        logger.close()
    write_evaluation_sidecar(output.with_name(f"{output.stem}.evals.jsonl"), result["history"])
    result["runtime_seconds"] = runtime
    result["archive_counters"] = counters
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path,
                        default=ROOT / "data/nasbench301/nb_models_1.0/xgb_v1.0")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/nasbench301/raw")
    parser.add_argument("--seed", type=int, action="append",
                        help="run selected seed(s), repeat option; defaults to 0-29")
    parser.add_argument("--resume", action="store_true",
                        help="skip only fully completed, accounting-valid artifacts")
    args = parser.parse_args(argv)
    seeds = tuple(args.seed) if args.seed else SEEDS
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in SEEDS for s in seeds):
        raise SystemExit("seeds must be distinct integers from 0 through 29")

    targets = [args.output_root / method / f"seed_{seed:02d}.jsonl"
               for method in ("random_search", "rea") for seed in seeds]
    artifacts = [p for target in targets for p in
                 (target, target.with_name(f"{target.stem}.evals.jsonl"),
                  target.with_name(target.name + ".part"))]
    pending = set()
    for method in ("random_search", "rea"):
        for seed in seeds:
            target = args.output_root / method / f"seed_{seed:02d}.jsonl"
            sidecar = target.with_name(f"{target.stem}.evals.jsonl")
            part = target.with_name(target.name + ".part")
            if part.exists():
                raise FileExistsError(f"unfinished run artifact needs inspection: {part}")
            if target.exists() or sidecar.exists():
                if not args.resume or not (target.is_file() and sidecar.is_file()):
                    raise FileExistsError(f"refusing to overwrite incomplete/existing artifacts: {target}")
                records = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()
                           if line.strip()]
                final = next((r for r in reversed(records) if "achieved_unique" in r), None)
                archive = None if final is None else (final.get("archive") or final.get("archive_counters"))
                if archive is None:
                    audit = next((r for r in reversed(records) if r.get("record_type") == "run_audit"), None)
                    archive = None if audit is None else audit.get("archive_counters")
                sidecar_rows = [line for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()]
                if (final is None or final.get("seed") != seed
                        or final.get("achieved_unique") != BUDGET or final.get("n_calls") != BUDGET
                        or archive is None or archive.get("unique_evaluations") != BUDGET
                        or archive.get("benchmark_calls") != BUDGET
                        or archive.get("raw_proposals") != archive.get("unique_evaluations", -1)
                           + archive.get("repeated_proposals", -2)
                        or archive.get("refused_at_budget") != 0 or archive.get("raw_cap_hit")
                        or len(sidecar_rows) != BUDGET):
                    raise ValueError(f"existing {method} seed {seed} artifacts failed resume validation")
                continue
            pending.add((method, seed))

    surrogate = OfficialSurrogate(args.model_dir)
    spec = nb301_spec()
    for method in ("random_search", "rea"):
        for seed in seeds:
            if (method, seed) not in pending:
                print(f"method={method} seed={seed} already complete; verified and skipped", flush=True)
                continue
            output = args.output_root / method / f"seed_{seed:02d}.jsonl"
            result = (_run_rs(seed, surrogate, spec, output) if method == "random_search"
                      else _run_rea(seed, surrogate, spec, output))
            print(f"method={method} seed={seed} unique={result['achieved_unique']} "
                  f"calls={result['n_calls']} stopped_by={result['stopped_by']} log={output}",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
