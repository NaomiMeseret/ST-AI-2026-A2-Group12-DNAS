"""Run one side of the matched NAS-Bench-201 HashOn/HashOff comparison.

Run from the repository root. The first side creates deterministic, class-distinct
initial populations; the other side validates and reuses those exact files.
Completed runs are skipped, missing sidecars are regenerated, and partial logs are
never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from src.archive import ClassBudgetWrapper, initial_population_classes
from src.representation import make_rngs, population_to_indices
from src.runlog import read_evaluation_history, write_evaluation_sidecar

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = {
    "hash_off": ROOT / "configs/hash_comparison/hash_off.json",
    "hash_on": ROOT / "configs/hash_comparison/hash_on.json",
}
DEFAULT_BENCHMARK = ROOT / "data/NAS-Bench-201-v1_1-096897.pth"
OUTPUT_ROOT = ROOT / "results/hash_comparison"


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _initial_population(seed: int, mu: int) -> np.ndarray:
    # Generate a shared set of distinct canonical classes once, independent of
    # which comparison arm is run first.
    return initial_population_classes(make_rngs(seed).init, mu, hash_dedup=True)


def ensure_initial_population(root: Path, seed: int, mu: int) -> np.ndarray:
    path = root / "initial_populations" / f"seed_{seed:02d}.json"
    expected = _initial_population(seed, mu)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("seed") != seed or payload.get("mu") != mu:
            raise ValueError(f"incompatible shared initial population: {path}")
        actual = np.asarray(payload.get("encodings"), dtype=np.int64)
        expected_digest = hashlib.sha256(
            json.dumps(actual.tolist(), separators=(",", ":")).encode()
        ).hexdigest()
        if payload.get("sha256") != expected_digest:
            raise ValueError(f"shared initial population checksum mismatch: {path}")
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError(f"shared initial population does not match deterministic seed {seed}: {path}")
        return actual.copy()
    if path.with_name(path.name + ".part").exists():
        raise FileExistsError(f"incomplete initial-population file exists: {path}.part")
    encodings = expected.tolist()
    digest = hashlib.sha256(json.dumps(encodings, separators=(",", ":")).encode()).hexdigest()
    _json(path, {"seed": seed, "mu": mu, "encodings": encodings, "sha256": digest})
    return expected


def load_config(variant: str) -> dict:
    return json.loads(CONFIG_PATHS[variant].read_text(encoding="utf-8"))


def _final_record(path: Path) -> dict:
    final = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if "history" in value:
                    final = value
    if final is None:
        raise ValueError(f"completed log has no final search record: {path}")
    return final


def _read_jsonl(path: Path) -> list[dict]:
    result = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid existing run log at {path}:{line_number}") from exc
            if isinstance(record, dict):
                result.append(record)
    return result


def _run_one(variant: str, config: dict, seed: int, population: np.ndarray,
             api, output_root: Path) -> str:
    run_dir = output_root / variant / "run_logs"
    target = run_dir / f"seed_{seed:02d}.jsonl"
    sidecar = run_dir / f"seed_{seed:02d}.evals.jsonl"
    partial = target.with_name(target.name + ".part")
    if target.exists():
        final = _final_record(target)
        records = _read_jsonl(target)
        header = next((row for row in records if "initial_population" in row and "config" in row), None)
        summary = next((row for row in records if row.get("hash_comparison_run_summary")), None)
        counters = final.get("archive") or {}
        expected_initial = population_to_indices(population).tolist()
        expected_config = {key: value for key, value in config.items() if key != "seeds"}
        expected_config["seed"] = seed
        if (header is None or header.get("seed") != seed
                or header.get("initial_population") != expected_initial
                or header.get("config") != expected_config
                or header.get("mutation_operator") != "standard"
                or final.get("stopped_by") != "max_unique"
                or final.get("achieved_unique") != config["max_unique"]
                or counters.get("benchmark_calls") != config["max_unique"]
                or summary is None):
            raise ValueError(f"existing run is incomplete or incompatible; preserving it: {target}")
        if not sidecar.exists():
            history = read_evaluation_history(target)
            write_evaluation_sidecar(sidecar, history)
        return "complete"
    if partial.exists() or sidecar.exists():
        raise FileExistsError(
            f"partial or orphaned run output exists for seed {seed}: "
            f"{partial if partial.exists() else sidecar}; preserving it and refusing to overwrite. "
            "After confirming no runner is active, move it to a backup before retrying."
        )

    from src.benchmark import Evaluator
    from src.search import run_nsga2
    evaluator = Evaluator(api=api, dataset="cifar10-valid", cache_enabled=True)
    mode = "class" if config["hash_dedup"] else "encoding"
    wrapped = ClassBudgetWrapper(
        evaluator, config["max_unique"], mode=mode,
        representative_rule=config["representative_rule"],
        max_raw_proposals=config["max_proposals"],
    )
    run_config = {key: value for key, value in config.items() if key != "seeds"}
    run_config["seed"] = seed

    from experiments.run_nsga2 import JsonlLogger
    logger = JsonlLogger(target)
    started = time.perf_counter()
    complete = False
    try:
        result = run_nsga2(
            run_config, wrapped, make_rngs(seed), logger,
            initial_population_override=population,
        )
        runtime = time.perf_counter() - started
        logger.log({"hash_comparison_run_summary": True, "seed": seed,
                    "runtime_seconds": runtime, "archive": wrapped.counters(),
                    "stopped_by": result["stopped_by"],
                    "achieved_unique": result["achieved_unique"]})
        complete = True
    finally:
        logger.close(complete)
    write_evaluation_sidecar(sidecar, result["history"])
    return "complete"


def _write_experiment_config(root: Path, configs: dict) -> None:
    payload = {
        "benchmark": "NAS-Bench-201",
        "benchmark_file": "data/NAS-Bench-201-v1_1-096897.pth",
        "dataset": "cifar10-valid",
        "hp": "12",
        "initial_population_policy": "same seed-specific 40 encodings for both arms; generated as 40 distinct canonical classes and saved under initial_populations/",
        "representative_policy": "min_encoding for HashOn; HashOff evaluates the submitted encoding",
        "arms": configs,
    }
    path = root / "experiment_config.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError(f"existing experiment configuration differs: {path}")
    else:
        _json(path, payload)


def run(variant: str, benchmark: Path, output_root: Path) -> int:
    config = load_config(variant)
    expected_benchmark = (ROOT / config["benchmark_file"]).resolve()
    if benchmark.resolve() != expected_benchmark:
        raise ValueError(f"benchmark path must be {expected_benchmark}")
    needs_run = False
    for seed in config["seeds"]:
        target = output_root / variant / "run_logs" / f"seed_{int(seed):02d}.jsonl"
        if not target.exists():
            for orphan in (target.with_name(target.name + ".part"),
                           target.with_name(target.stem + ".evals.jsonl")):
                if orphan.exists():
                    raise FileExistsError(f"preserving partial or orphaned output: {orphan}")
            needs_run = True
    if needs_run and not benchmark.is_file():
        raise FileNotFoundError(f"NAS-Bench-201 benchmark file not found: {benchmark}")
    configs = {name: load_config(name) for name in CONFIG_PATHS}
    _write_experiment_config(output_root, configs)
    for seed in config["seeds"]:
        ensure_initial_population(output_root, int(seed), int(config["mu"]))

    api = None
    for seed in config["seeds"]:
        population = ensure_initial_population(output_root, int(seed), int(config["mu"]))
        if api is None and not (output_root / variant / "run_logs" / f"seed_{int(seed):02d}.jsonl").exists():
            from nas_201_api import NASBench201API
            api = NASBench201API(str(benchmark), verbose=False)
        status = _run_one(variant, config, int(seed), population, api, output_root)
        print(f"variant={variant} seed={int(seed):02d} status={status}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(CONFIG_PATHS), required=True)
    parser.add_argument("--benchmark-file", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    return run(args.variant, args.benchmark_file, args.output_root)


if __name__ == "__main__":
    raise SystemExit(main())
