"""Read test accuracy for candidates selected after search has completed.

Input is a JSON object with a ``candidates`` list. Each selected candidate has
``dataset`` (protocol name), ``method``, integer ``seed``, ``tier``, numeric
``cap``, project ``architecture_index`` (the six-code base-5 index), six-code
``encoding``, ``validation_error``, and ``flops``. A tier with no candidate is
represented explicitly by ``status: "no_candidate"`` and null architecture,
objective, and index fields. The reader never selects candidates.

Run with::

    ./.venv/bin/python -m analysis.test_accuracy \\
      --input results/processed/tiers/selected_candidates.json \\
      --benchmark data/NAS-Bench-201-v1_1-096897.pth

Results are written to ``results/processed/test_accuracy/<input-stem>_test_accuracy.json``.
Each result keeps the selection metadata and adds API index, test accuracy,
``hp``, test split, trial count, and a status. Unavailable benchmark lookups
are recorded with null accuracy and an error; they are never replaced with an
invented value.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

from src.benchmark.architecture import arch_to_benchmark_string
from src.representation import as_arch, is_valid, to_index

DATASET_LOOKUP = {
    "cifar10-valid": ("cifar10", "ori-test"),
    "cifar100": ("cifar100", "x-test"),
    "ImageNet16-120": ("ImageNet16-120", "x-test"),
}
FIDELITY = "200"
INPUT_REQUIRED = {
    "dataset", "method", "seed", "tier", "cap", "architecture_index",
    "encoding", "validation_error", "flops",
}


class TestAccuracyError(ValueError):
    """Raised for an invalid selected-candidate input file or record."""


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise TestAccuracyError(f"{field} must be a finite number")
    return float(value)


def _validate_candidate(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TestAccuracyError("each candidate must be a JSON object")
    status = raw.get("status", "selected")
    common = {"dataset", "method", "seed", "tier", "cap"}
    if not common.issubset(raw):
        raise TestAccuracyError(f"candidate is missing fields: {sorted(common - set(raw))}")
    if raw["dataset"] not in DATASET_LOOKUP:
        raise TestAccuracyError(f"unsupported protocol dataset: {raw['dataset']!r}")
    if not isinstance(raw["method"], str) or not raw["method"]:
        raise TestAccuracyError("method must be a non-empty string")
    if isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int):
        raise TestAccuracyError("seed must be an integer")
    if isinstance(raw["tier"], bool) or not isinstance(raw["tier"], (int, str)):
        raise TestAccuracyError("tier must be an integer or string")
    result = {key: raw[key] for key in ("dataset", "method", "seed", "tier")}
    result["cap"] = _finite_number(raw["cap"], "cap")
    result["status"] = status
    if status == "no_candidate":
        for key in ("architecture_index", "encoding", "validation_error", "flops"):
            if raw.get(key) is not None:
                raise TestAccuracyError(f"no_candidate records must set {key} to null")
        return {**result, "architecture_index": None, "encoding": None,
                "validation_error": None, "flops": None}
    if status != "selected":
        raise TestAccuracyError(f"unsupported candidate status: {status!r}")
    if not INPUT_REQUIRED.issubset(raw):
        raise TestAccuracyError(f"selected candidate is missing fields: {sorted(INPUT_REQUIRED - set(raw))}")
    if not is_valid(raw["encoding"]):
        raise TestAccuracyError("encoding must contain six operation codes in 0..4")
    encoding = as_arch(raw["encoding"])
    index = raw["architecture_index"]
    if isinstance(index, bool) or not isinstance(index, int) or index != to_index(encoding):
        raise TestAccuracyError("architecture_index must match the encoding's project index")
    result.update({
        "architecture_index": index,
        "encoding": list(encoding),
        "validation_error": _finite_number(raw["validation_error"], "validation_error"),
        "flops": _finite_number(raw["flops"], "flops"),
    })
    return result


def _lookup_test_accuracy(candidate: Mapping[str, Any], api: Any) -> dict[str, Any]:
    row = dict(candidate)
    row.update({
        "benchmark_index": None,
        "test_accuracy": None,
        "fidelity": FIDELITY,
        "test_split": None,
        "trial_count": None,
    })
    if row["status"] == "no_candidate":
        row["test_split"] = DATASET_LOOKUP[row["dataset"]][1]
        return row

    benchmark_dataset, split = DATASET_LOOKUP[row["dataset"]]
    row["test_split"] = split
    try:
        architecture_string = arch_to_benchmark_string(row["encoding"])
        benchmark_index = api.query_index_by_arch(architecture_string)
        if benchmark_index == -1:
            raise LookupError(f"architecture not found by NAS-Bench-201: {architecture_string}")
        info = api.query_meta_info_by_index(benchmark_index, hp=FIDELITY)
        metrics = info.get_metrics(benchmark_dataset, split, iepoch=None, is_random=False)
        accuracy = _finite_number(metrics["accuracy"], "API test accuracy")
        seeds = info.get_dataset_seeds(benchmark_dataset)
        if not seeds:
            raise LookupError(f"no benchmark trials available for {benchmark_dataset}")
    except (KeyError, LookupError, ValueError, TypeError) as exc:
        row["status"] = "unavailable_benchmark_record"
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    row.update({
        "benchmark_index": int(benchmark_index),
        "test_accuracy": accuracy,
        "trial_count": len(seeds),
        "status": "evaluated",
    })
    return row


def read_candidates(path: str | Path) -> list[dict[str, Any]]:
    """Read T17's selected-candidate JSON input contract."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TestAccuracyError(f"cannot read selected candidates: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise TestAccuracyError("input must be a schema_version 1 JSON object")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        raise TestAccuracyError("input field 'candidates' must be a list")
    return [_validate_candidate(candidate) for candidate in candidates]


def evaluate_candidates(candidates: list[dict[str, Any]], api: Any) -> dict[str, Any]:
    """Evaluate only the supplied candidates; this function performs no selection."""
    validated = [_validate_candidate(candidate) for candidate in candidates]
    results = [_lookup_test_accuracy(candidate, api) for candidate in validated]
    return {
        "schema_version": 1,
        "fidelity": FIDELITY,
        "trial_aggregation": "API mean across all available trials (is_random=False)",
        "results": results,
        "summary": {
            "selected_candidates": sum(row["status"] != "no_candidate" for row in results),
            "evaluated": sum(row["status"] == "evaluated" for row in results),
            "no_candidate": sum(row["status"] == "no_candidate" for row in results),
            "unavailable": sum(row["status"] == "unavailable_benchmark_record" for row in results),
        },
    }


def _load_api(benchmark_path: str | Path) -> Any:
    path = Path(benchmark_path)
    if not path.is_file():
        raise FileNotFoundError(f"NAS-Bench-201 benchmark file not found: {path}")
    from nas_201_api import NASBench201API

    return NASBench201API(str(path), verbose=False)


def write_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        raise TestAccuracyError(f"stale temporary report exists: {temporary}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read post-search NAS-Bench-201 test accuracy.")
    parser.add_argument("--input", type=Path, required=True, help="T17 selected-candidate JSON")
    parser.add_argument("--benchmark", type=Path, default=Path("data/NAS-Bench-201-v1_1-096897.pth"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    candidates = read_candidates(args.input)
    if any(candidate["status"] == "selected" for candidate in candidates):
        api = _load_api(args.benchmark)
    else:
        api = None
    report = evaluate_candidates(candidates, api)
    output = args.output or Path("results/processed/test_accuracy") / f"{args.input.stem}_test_accuracy.json"
    write_report(output, report)
    print(f"Wrote test-accuracy results to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
