"""Exhaustively evaluate NAS-Bench-201 and write exact Pareto-front artifacts.

Run from the repository root with::

    ./.venv/bin/python -m analysis.exact_front --benchmark data/NAS-Bench-201-v1_1-096897.pth

The benchmark API is initialized only by the command-line execution path, once
for all three datasets. Intermediate snapshots are stored in
``results/processed/exact/intermediate/<dataset>.json``. A snapshot contains
its schema and benchmark identity plus complete ``index``, ``encoding``,
``f1``, and ``f2`` records. Snapshots are replaced atomically every 100 new
evaluations and after the final evaluation. On restart, complete matching
records are reused; malformed, duplicate, inconsistent, or incompatible
records stop the run. Up to 99 evaluations since the last checkpoint may be
repeated after interruption. Final artifacts are written atomically only
after all expected architecture indices have been verified.

The project's chosen nearest-rank cap rule is implemented as written. The
Phase 2 plan requires four fixed caps but does not specify this calculation
method.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from src.representation import SPACE_SIZE, from_index, is_feasible, is_valid

DATASETS = ("cifar10-valid", "cifar100", "ImageNet16-120")
OUTPUT_FILENAMES = {
    "cifar10-valid": "cifar10.json",
    "cifar100": "cifar100.json",
    "ImageNet16-120": "ImageNet16-120.json",
}
FIDELITY = "12"
VALIDATION_SPLIT = "x-valid"
EXPECTED_CIFAR10_FRONT_COUNT = 27
SCHEMA_VERSION = 1
CHECKPOINT_SCHEMA_VERSION = 2
DEFAULT_OUTPUT_DIR = Path("results/processed/exact")
DEFAULT_INTERMEDIATE_DIR = DEFAULT_OUTPUT_DIR / "intermediate"


class ExactFrontError(ValueError):
    """Raised when an exhaustive evaluation or its saved records are invalid."""


def enumerate_architectures() -> Iterable[tuple[int, ...]]:
    """Yield every valid six-operation architecture in project-index order."""
    for index in range(SPACE_SIZE):
        yield from_index(index)


def _record_from_mapping(record: Mapping[str, Any], *, expected_index: int | None = None) -> dict[str, Any]:
    required = {"index", "encoding", "f1", "f2"}
    if set(record) != required:
        raise ExactFrontError(
            f"evaluation record fields must be {sorted(required)}, got {sorted(record)}"
        )
    index = record["index"]
    if isinstance(index, bool) or not isinstance(index, int):
        raise ExactFrontError(f"architecture index must be an integer, got {index!r}")
    if not 0 <= index < SPACE_SIZE:
        raise ExactFrontError(f"architecture index is out of range: {index}")
    encoding = record["encoding"]
    if not is_valid(encoding) or tuple(encoding) != from_index(index):
        raise ExactFrontError(f"encoding does not match architecture index {index}")
    if expected_index is not None and index != expected_index:
        raise ExactFrontError(f"record index {index} does not match requested index {expected_index}")
    f1, f2 = record["f1"], record["f2"]
    if isinstance(f1, bool) or not isinstance(f1, (int, float)) or not math.isfinite(float(f1)):
        raise ExactFrontError(f"f1 must be a finite number for index {index}")
    if isinstance(f2, bool) or not isinstance(f2, (int, float)) or not math.isfinite(float(f2)):
        raise ExactFrontError(f"f2 must be a finite number for index {index}")
    f1, f2 = float(f1), float(f2)
    if not 0.0 <= f1 <= 1.0:
        raise ExactFrontError(f"f1 must be a validation-error fraction in [0, 1] for index {index}")
    if f2 < 0.0:
        raise ExactFrontError(f"f2 must be non-negative for index {index}")
    return {"index": index, "encoding": list(from_index(index)), "f1": f1, "f2": f2}


def _expected_metadata(dataset: str, benchmark_identity: Any, n_encodings: int) -> dict[str, Any]:
    if dataset not in DATASETS:
        raise ExactFrontError(f"unsupported dataset: {dataset!r}")
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "n_encodings": n_encodings,
        "benchmark_identity": benchmark_identity,
        "fidelity": FIDELITY,
        "validation_split": VALIDATION_SPLIT,
        "iepoch": None,
        "is_random": False,
    }


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON through a same-directory temporary file and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    if temp_path.exists():
        raise ExactFrontError(f"stale temporary file needs inspection: {temp_path}")
    try:
        with temp_path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        finally:
            raise


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ExactFrontError(f"cannot read valid JSON from {path}: {exc}") from exc


def _validate_evaluations(raw: Any, *, n_encodings: int) -> dict[int, dict[str, Any]]:
    if not isinstance(raw, list):
        raise ExactFrontError("checkpoint evaluations must be a list")
    evaluations: dict[int, dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ExactFrontError("checkpoint contains a non-object evaluation record")
        record = _record_from_mapping(item)
        index = record["index"]
        if index >= n_encodings:
            raise ExactFrontError(f"checkpoint index {index} is outside this evaluation range")
        if index in evaluations:
            raise ExactFrontError(f"duplicate architecture index in checkpoint: {index}")
        evaluations[index] = record
    return evaluations


def _checkpoint_integrity(evaluations: Iterable[Mapping[str, Any]]) -> str:
    """Hash canonical evaluation records to detect accidental checkpoint edits."""
    canonical = json.dumps(
        list(evaluations), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_checkpoint(
    path: Path,
    expected_metadata: Mapping[str, Any],
    *,
    n_encodings: int,
) -> dict[int, dict[str, Any]]:
    temp_path = path.with_name(path.name + ".tmp")
    if temp_path.exists():
        raise ExactFrontError(f"interrupted checkpoint write detected: {temp_path}")
    if not path.exists():
        return {}
    payload = _read_json(path)
    if (
        not isinstance(payload, dict)
        or set(payload) != {"checkpoint_schema_version", "metadata", "evaluations", "integrity_sha256"}
        or payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION
        or payload.get("metadata") != dict(expected_metadata)
    ):
        raise ExactFrontError(f"checkpoint metadata is incompatible: {path}")
    evaluations = _validate_evaluations(payload.get("evaluations"), n_encodings=n_encodings)
    actual_integrity = _checkpoint_integrity(
        evaluations[index] for index in sorted(evaluations)
    )
    if payload.get("integrity_sha256") != actual_integrity:
        raise ExactFrontError(f"checkpoint integrity validation failed: {path}")
    return evaluations


def _save_checkpoint(
    path: Path,
    metadata: Mapping[str, Any],
    evaluations: Mapping[int, Mapping[str, Any]],
) -> None:
    records = [evaluations[i] for i in sorted(evaluations)]
    payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "metadata": dict(metadata),
        "evaluations": records,
        "integrity_sha256": _checkpoint_integrity(records),
    }
    _atomic_json_write(path, payload)


def _pareto_front(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return all nondominated architecture records, retaining objective ties.

    Sorting the unique objective vectors by (f1, f2) lets a sweep keep a point
    only when it improves the best f2 seen at a lower or equal f1. All
    architectures with a retained vector are preserved. Complexity is
    O(N log N), rather than applying the pairwise selection sorter to 15,625
    rows.
    """
    groups: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for raw in records:
        record = _record_from_mapping(raw)
        groups.setdefault((record["f1"], record["f2"]), []).append(record)

    front: list[dict[str, Any]] = []
    best_f2 = math.inf
    for (f1, f2), tied_records in sorted(groups.items()):
        if f2 < best_f2:
            front.extend(tied_records)
            best_f2 = f2
    return sorted(front, key=lambda item: (item["f1"], item["f2"], item["index"]))


def _normalization_bounds(records: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    rows = list(records)
    if not rows:
        raise ExactFrontError("cannot calculate normalization bounds from no records")
    return {
        "f1_min": min(float(row["f1"]) for row in rows),
        "f1_max": max(float(row["f1"]) for row in rows),
        "f2_min": min(float(row["f2"]) for row in rows),
        "f2_max": max(float(row["f2"]) for row in rows),
    }


def calculate_flops_caps(front: Iterable[Mapping[str, Any]]) -> list[float]:
    """Return four distinct nearest-rank quartiles of exact-front FLOPs."""
    distinct = sorted({float(row["f2"]) for row in front})
    if len(distinct) < 4:
        raise ExactFrontError(
            "cannot produce four distinct FLOPs caps from fewer than four distinct front FLOPs values"
        )
    caps = [distinct[math.ceil(k * len(distinct) / 4) - 1] for k in range(1, 5)]
    if len(set(caps)) != 4:
        raise ExactFrontError("nearest-rank quartiles produced duplicate FLOPs caps")
    return caps


def _select_reference_candidates(
    front: Iterable[Mapping[str, Any]], caps: Iterable[float]
) -> list[dict[str, Any]]:
    rows = list(front)
    selected = []
    for cap in caps:
        eligible = [row for row in rows if float(row["f2"]) <= float(cap)]
        if not eligible:
            raise ExactFrontError(f"exact-front tier has no candidate under FLOPs cap {cap}")
        candidate = min(eligible, key=lambda row: (row["f1"], row["f2"], row["index"]))
        selected.append({"cap": float(cap), "candidate": dict(candidate)})
    return selected


def build_dataset_artifact(
    dataset: str,
    evaluations: Mapping[int, Mapping[str, Any]],
    *,
    benchmark_identity: Any = "injected-evaluator",
    expected_n_encodings: int = SPACE_SIZE,
    warn_on_cifar10_mismatch: bool = True,
) -> dict[str, Any]:
    """Build the final dataset artifact from a complete index-to-objectives map."""
    if dataset not in DATASETS:
        raise ExactFrontError(f"unsupported dataset: {dataset!r}")
    if expected_n_encodings < 1 or expected_n_encodings > SPACE_SIZE:
        raise ExactFrontError(f"invalid expected encoding count: {expected_n_encodings}")
    expected_indices = set(range(expected_n_encodings))
    if set(evaluations) != expected_indices:
        missing = sorted(expected_indices - set(evaluations))
        extra = sorted(set(evaluations) - expected_indices)
        raise ExactFrontError(
            f"evaluation coverage incomplete: missing={len(missing)}, extra={len(extra)}"
        )
    records = []
    for index in range(expected_n_encodings):
        raw = evaluations[index]
        records.append(_record_from_mapping(raw, expected_index=index))

    front = _pareto_front(records)
    infeasible_count = sum(not is_feasible(row["encoding"]) for row in front)
    bounds = _normalization_bounds(records)
    caps = calculate_flops_caps(front)
    tier_reference_candidates = _select_reference_candidates(front, caps)
    count_check = {
        "expected": EXPECTED_CIFAR10_FRONT_COUNT,
        "actual": len(front),
        "matches": len(front) == EXPECTED_CIFAR10_FRONT_COUNT,
    } if dataset == "cifar10-valid" else None
    if dataset == "cifar10-valid" and not count_check["matches"] and warn_on_cifar10_mismatch:
        warnings.warn(
            f"CIFAR-10 exact-front count is {len(front)}, expected verification count is "
            f"{EXPECTED_CIFAR10_FRONT_COUNT}; investigate without forcing the result",
            RuntimeWarning,
            stacklevel=2,
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "benchmark_identity": benchmark_identity,
        "fidelity": FIDELITY,
        "validation_metric": VALIDATION_SPLIT,
        "iepoch": None,
        "is_random": False,
        "n_encodings": expected_n_encodings,
        "normalization_bounds": bounds,
        "exact_front_count": len(front),
        "infeasible_front_count": infeasible_count,
        "exact_front": [
            {**row, "feasible": is_feasible(row["encoding"])} for row in front
        ],
        "flops_caps": caps,
        "exact_front_tier_reference_candidates": tier_reference_candidates,
        "cifar10_expected_front_count_check": count_check,
    }


def _validate_final_artifact(
    payload: Any,
    *,
    metadata: Mapping[str, Any],
    expected_n_encodings: int,
) -> dict[str, Any]:
    required = {
        "schema_version", "dataset", "benchmark_identity", "fidelity",
        "validation_metric", "iepoch", "is_random", "n_encodings",
        "normalization_bounds", "exact_front_count", "infeasible_front_count",
        "exact_front", "flops_caps", "exact_front_tier_reference_candidates",
        "cifar10_expected_front_count_check",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ExactFrontError("existing final artifact is incomplete")
    expected = _expected_metadata(metadata["dataset"], metadata["benchmark_identity"], expected_n_encodings)
    for key in ("schema_version", "dataset", "benchmark_identity", "fidelity", "validation_split", "iepoch", "is_random", "n_encodings"):
        artifact_key = "validation_metric" if key == "validation_split" else key
        if payload.get(artifact_key) != expected[key]:
            raise ExactFrontError(f"existing final artifact has incompatible {artifact_key}")
    bounds = payload.get("normalization_bounds")
    if not isinstance(bounds, dict) or set(bounds) != {"f1_min", "f1_max", "f2_min", "f2_max"}:
        raise ExactFrontError("existing final artifact has invalid normalization bounds")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))
        for value in bounds.values()
    ) or bounds["f1_min"] > bounds["f1_max"] or bounds["f2_min"] > bounds["f2_max"]:
        raise ExactFrontError("existing final artifact has non-finite or reversed normalization bounds")
    front = payload.get("exact_front")
    if not isinstance(front, list) or len(front) != payload.get("exact_front_count"):
        raise ExactFrontError("existing final artifact has incomplete exact-front records")
    seen = set()
    for row in front:
        if not isinstance(row, dict) or set(row) != {"index", "encoding", "f1", "f2", "feasible"}:
            raise ExactFrontError("existing final artifact contains an invalid front record")
        if not isinstance(row["feasible"], bool):
            raise ExactFrontError("existing final artifact has a non-boolean feasibility field")
        checked = _record_from_mapping({k: row[k] for k in ("index", "encoding", "f1", "f2")})
        if checked["index"] in seen or bool(row["feasible"]) != is_feasible(checked["encoding"]):
            raise ExactFrontError("existing final artifact has duplicate identity or wrong feasibility")
        seen.add(checked["index"])
    if payload.get("infeasible_front_count") != sum(
        not is_feasible(row["encoding"]) for row in front
    ):
        raise ExactFrontError("existing final artifact has an incorrect infeasible-front count")
    objective_records = [
        {key: row[key] for key in ("index", "encoding", "f1", "f2")}
        for row in front
    ]
    caps = payload.get("flops_caps")
    if not isinstance(caps, list) or len(caps) != 4 or len(set(caps)) != 4:
        raise ExactFrontError("existing final artifact must contain four distinct FLOPs caps")
    if any(isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(float(cap)) for cap in caps):
        raise ExactFrontError("existing final artifact has an invalid FLOPs cap")
    if caps != calculate_flops_caps(front):
        raise ExactFrontError("existing final artifact caps do not match the protocol rule")
    if {row["index"] for row in _pareto_front(objective_records)} != seen:
        raise ExactFrontError("existing final artifact contains dominated or incomplete front records")
    expected_tiers = _select_reference_candidates(objective_records, caps)
    if payload.get("exact_front_tier_reference_candidates") != expected_tiers:
        raise ExactFrontError("existing final artifact has invalid tier reference candidates")
    if metadata["dataset"] == "cifar10-valid":
        check = payload.get("cifar10_expected_front_count_check")
        if check != {
            "expected": EXPECTED_CIFAR10_FRONT_COUNT,
            "actual": len(front),
            "matches": len(front) == EXPECTED_CIFAR10_FRONT_COUNT,
        }:
            raise ExactFrontError("existing final artifact has an invalid CIFAR-10 count check")
    elif payload.get("cifar10_expected_front_count_check") is not None:
        raise ExactFrontError("non-CIFAR-10 artifact must not contain the CIFAR-10 count check")
    return payload


def evaluate_dataset(
    dataset: str,
    evaluator: Any,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    intermediate_dir: str | Path = DEFAULT_INTERMEDIATE_DIR,
    benchmark_identity: Any = "injected-evaluator",
    checkpoint_interval: int = 100,
    indices: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Resume or complete one dataset's exhaustive evaluation and exact front.

    ``indices`` is an injection seam for small synthetic tests. The CLI always
    evaluates the complete NAS-Bench-201 space.
    """
    if dataset not in DATASETS:
        raise ExactFrontError(f"unsupported dataset: {dataset!r}")
    if isinstance(checkpoint_interval, bool) or checkpoint_interval < 1:
        raise ExactFrontError("checkpoint_interval must be a positive integer")
    indices = list(range(SPACE_SIZE)) if indices is None else list(indices)
    if not indices or any(isinstance(i, bool) or not isinstance(i, int) for i in indices):
        raise ExactFrontError("indices must be a non-empty list of integer indices")
    if len(set(indices)) != len(indices):
        raise ExactFrontError("requested architecture indices contain duplicates")
    if any(i < 0 or i >= SPACE_SIZE for i in indices):
        raise ExactFrontError("requested architecture index is out of range")
    expected_n_encodings = len(indices)
    if set(indices) != set(range(expected_n_encodings)):
        raise ExactFrontError("indices must cover a contiguous range starting at zero")

    output_dir, intermediate_dir = Path(output_dir), Path(intermediate_dir)
    final_path = output_dir / OUTPUT_FILENAMES[dataset]
    checkpoint_path = intermediate_dir / f"{dataset}.json"
    metadata = _expected_metadata(dataset, benchmark_identity, expected_n_encodings)

    final_temp_path = final_path.with_name(final_path.name + ".tmp")
    if final_temp_path.exists() and not final_path.exists():
        raise ExactFrontError(f"interrupted final-artifact write detected: {final_temp_path}")
    if final_path.exists():
        if final_temp_path.exists():
            raise ExactFrontError(f"interrupted final-artifact write detected: {final_temp_path}")
        existing = _read_json(final_path)
        existing = _validate_final_artifact(
            existing, metadata=metadata, expected_n_encodings=expected_n_encodings
        )
        saved_evaluations = _load_checkpoint(
            checkpoint_path, metadata, n_encodings=expected_n_encodings
        )
        if set(saved_evaluations) != set(range(expected_n_encodings)):
            raise ExactFrontError("final artifact exists without a complete matching evaluation checkpoint")
        rebuilt = build_dataset_artifact(
            dataset,
            saved_evaluations,
            benchmark_identity=benchmark_identity,
            expected_n_encodings=expected_n_encodings,
            warn_on_cifar10_mismatch=False,
        )
        if existing != rebuilt:
            raise ExactFrontError("final artifact does not match its complete evaluation checkpoint")
        return existing

    evaluations = _load_checkpoint(
        checkpoint_path, metadata, n_encodings=expected_n_encodings
    )
    pending_since_save = 0
    for index in indices:
        if index in evaluations:
            continue
        encoding = from_index(index)
        objectives = evaluator.evaluate(encoding)
        if not isinstance(objectives, (tuple, list)) or len(objectives) != 2:
            raise ExactFrontError(f"evaluator must return (f1, f2), got {objectives!r}")
        record = _record_from_mapping({
            "index": index,
            "encoding": list(encoding),
            "f1": float(objectives[0]),
            "f2": float(objectives[1]),
        }, expected_index=index)
        evaluations[index] = record
        pending_since_save += 1
        if pending_since_save >= checkpoint_interval:
            _save_checkpoint(checkpoint_path, metadata, evaluations)
            pending_since_save = 0

    if set(evaluations) != set(range(expected_n_encodings)):
        raise ExactFrontError("not all unique architecture indices were evaluated")
    _save_checkpoint(checkpoint_path, metadata, evaluations)
    artifact = build_dataset_artifact(
        dataset,
        evaluations,
        benchmark_identity=benchmark_identity,
        expected_n_encodings=expected_n_encodings,
    )
    _atomic_json_write(final_path, artifact)
    return artifact


def _load_real_api(benchmark_path: Path) -> tuple[Any, dict[str, Any]]:
    """Import and initialize NAS-Bench-201 only when real execution is requested."""
    if not benchmark_path.is_file():
        raise FileNotFoundError(f"NAS-Bench-201 benchmark file not found: {benchmark_path}")
    from nas_201_api import NASBench201API

    stat = benchmark_path.stat()
    identity = {
        "filename": benchmark_path.name,
        "size_bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
    }
    api = NASBench201API(str(benchmark_path), verbose=False)
    return api, identity


def run_all_datasets(
    *,
    api: Any | None = None,
    evaluator_factory: Callable[[str], Any] | None = None,
    benchmark_path: str | Path = Path("data/NAS-Bench-201-v1_1-096897.pth"),
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    intermediate_dir: str | Path = DEFAULT_INTERMEDIATE_DIR,
    benchmark_identity: Any | None = None,
    checkpoint_interval: int = 100,
    indices: Iterable[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Calculate all datasets, sharing a single API instance when applicable."""
    if evaluator_factory is None:
        if api is None:
            api, loaded_identity = _load_real_api(Path(benchmark_path))
            benchmark_identity = benchmark_identity or loaded_identity
        if benchmark_identity is None:
            benchmark_identity = "injected-api"

        def evaluator_factory(dataset: str) -> Any:
            from src.benchmark import Evaluator

            return Evaluator(api=api, dataset=dataset, cache_enabled=True)

    if benchmark_identity is None:
        benchmark_identity = "injected-evaluator"

    results = {}
    for dataset in DATASETS:
        evaluator = evaluator_factory(dataset)
        results[dataset] = evaluate_dataset(
            dataset,
            evaluator,
            output_dir=output_dir,
            intermediate_dir=intermediate_dir,
            benchmark_identity=benchmark_identity,
            checkpoint_interval=checkpoint_interval,
            indices=indices,
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exhaustively calculate NAS-Bench-201 exact fronts.")
    parser.add_argument("--benchmark", type=Path, default=Path("data/NAS-Bench-201-v1_1-096897.pth"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--intermediate-dir", type=Path, default=DEFAULT_INTERMEDIATE_DIR)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    args = parser.parse_args(argv)
    results = run_all_datasets(
        benchmark_path=args.benchmark,
        output_dir=args.output_dir,
        intermediate_dir=args.intermediate_dir,
        checkpoint_interval=args.checkpoint_interval,
    )
    for dataset, artifact in results.items():
        expected = artifact["cifar10_expected_front_count_check"]
        check = (
            f", expected CIFAR-10 count {expected['expected']} "
            f"({'match' if expected['matches'] else 'MISMATCH'})"
            if expected is not None else ""
        )
        print(f"{dataset}: front={artifact['exact_front_count']} encodings={artifact['n_encodings']}{check}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
