"""Verify the installed EvoXBench C-10/MOP3 package and local database/data."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmarks.evoxbench import (  # noqa: E402
    BENCHMARK_VERSION, EvoXEvaluator, load_official_benchmark, random_architecture,
)
from src.benchmarks.evoxbench.config import (  # noqa: E402
    DEFAULT_DATA_PATH, DEFAULT_DATABASE_PATH, FLOPS_DIVISOR, OBJECTIVE_INDICES,
    OFFICIAL_FLOPS_UNIT, PROJECT_FLOPS_UNIT, RAW_OBJECTIVE_NAMES,
)


def verify(benchmark=None, *, database_path=DEFAULT_DATABASE_PATH, data_path=DEFAULT_DATA_PATH,
           n: int = 20, factory_spec: str | None = None,
           flops_divisor: float = FLOPS_DIVISOR) -> dict:
    if n < 1:
        raise ValueError("n must be positive")
    backend = benchmark if benchmark is not None else load_official_benchmark(
        database_path, data_path, factory_spec=factory_spec
    )
    evaluator = EvoXEvaluator(backend, database_path=database_path, data_path=data_path,
                              cache_enabled=False, flops_divisor=flops_divisor)
    rng = np.random.default_rng(120301)
    encodings = []
    seen = set()
    while len(encodings) < n:
        arch = random_architecture(rng)
        if arch not in seen:
            seen.add(arch)
            encodings.append(arch)

    raw_values, selected_values = [], []
    order_matches = True
    for arch in encodings:
        objectives = evaluator.evaluate(arch)
        info = evaluator.info(arch)
        raw = info["raw_objective_values"]
        raw_values.append(raw)
        selected_values.append(objectives)
        raw_error = raw[0] / 100.0
        expected = (raw_error, raw[2] / flops_divisor)
        order_matches &= len(objectives) == 2 and objectives == expected

    repeated_arch = encodings[0]
    repeated_first = tuple(selected_values[0])
    repeated_second = evaluator.evaluate(repeated_arch)
    deterministic = repeated_first == repeated_second
    values = np.asarray(raw_values, dtype=float)
    val = values[:, 0]
    if np.min(val) >= 0 and np.max(val) <= 100 and np.max(val) > 1:
        error_scale = "percent"
    else:
        error_scale = "unknown"
    try:
        package_version = importlib.metadata.version("evoxbench")
    except importlib.metadata.PackageNotFoundError:
        package_version = "unknown"
    return {
        "benchmark_version": package_version,
        "expected_version": BENCHMARK_VERSION,
        "task": "C-10/MOP3",
        "database_path": str(Path(database_path).resolve()),
        "data_path": str(Path(data_path).resolve()),
        "n": n,
        "checks": {
            "package_version": package_version == BENCHMARK_VERSION,
            "loads": True,
            "finite_three_objectives": bool(np.isfinite(values).all() and values.shape == (n, 3)),
            "objective_order_and_parameter_exclusion": bool(order_matches),
            "validation_error_is_percent": error_scale == "percent",
            "normalized_objectives_disabled": info.get("normalized_objectives") is False,
            "test_split_disabled": info.get("true_eval") is False,
            "official_flops_unit_confirmed": OFFICIAL_FLOPS_UNIT == "millions" and flops_divisor == 1.0,
            "deterministic_when_requeried": deterministic,
            "uncached_call_accounting": evaluator.n_calls() == n + 1,
        },
        "validation_error_scale_observed": evaluator.run_metadata["validation_error_scale_observed"] or error_scale,
        "official_flops_unit": OFFICIAL_FLOPS_UNIT,
        "project_flops_unit": PROJECT_FLOPS_UNIT,
        "flops_divisor": flops_divisor,
        "validation_error_min": float(val.min()),
        "validation_error_max": float(val.max()),
        "parameters_min": float(values[:, 1].min()),
        "parameters_max": float(values[:, 1].max()),
        "flops_min": float(values[:, 2].min()),
        "flops_max": float(values[:, 2].max()),
        "official_raw_objective_order": list(RAW_OBJECTIVE_NAMES),
        "objective_indices_used": list(OBJECTIVE_INDICES),
        "objective_examples": [[float(a), float(b)] for a, b in selected_values[:3]],
        "deterministic_repeat_observed": deterministic,
        "metadata_sample": evaluator.info(encodings[0]),
        "status": "verified" if all((
            package_version == BENCHMARK_VERSION,
            order_matches,
            error_scale == "percent",
            info.get("normalized_objectives") is False,
            info.get("true_eval") is False,
            OFFICIAL_FLOPS_UNIT == "millions",
            flops_divisor == 1.0,
            deterministic,
        ))
        else "needs_review",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/evoxbench/benchmark_verification.json"))
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--factory", default=None, help="verified factory path in module:attribute form")
    parser.add_argument("--flops-divisor", type=float, default=FLOPS_DIVISOR,
                        help="divide official FLOPs by this to obtain MFLOPs after confirming its unit")
    args = parser.parse_args()
    result = verify(database_path=args.database, data_path=args.data, n=args.n,
                    factory_spec=args.factory, flops_divisor=args.flops_divisor)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"status={result['status']} n={result['n']} output={args.out}")
    return 0 if result["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
