"""Build FLOPs-tier summaries and HV/IGD plots from saved NAS-Bench-201 runs.

This module reads run evaluation sidecars and T5 exact-front artifacts only. It
never initializes the benchmark API and never reads test accuracy. Run from the
repository root with ``python -m analysis.tiers``.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping

from src.representation import is_valid, to_index

DATASETS = {
    "cifar10": "cifar10-valid",
    "cifar100": "cifar100",
    "ImageNet16-120": "ImageNet16-120",
}
METHODS = {
    "cifar10": (
        "nsga2_repair", "nsga2_no_repair", "nsga2_mutation_off",
        "nsga2_crossover_off", "nsga2_cache_off", "nsga2_diversity",
        "random_search", "rea", "moead", "zc_rank",
    ),
    "cifar100": (
        "nsga2_repair", "nsga2_no_repair", "nsga2_mutation_off",
        "nsga2_crossover_off", "nsga2_cache_off", "random_search",
        "rea", "moead", "zc_rank",
    ),
    "ImageNet16-120": (
        "nsga2_repair", "nsga2_no_repair", "nsga2_mutation_off",
        "nsga2_crossover_off", "nsga2_cache_off", "random_search",
        "rea", "moead", "zc_rank",
    ),
}
SEEDS = tuple(range(30))
BUDGETS = (500, 1000)
CHECKPOINTS = tuple(sorted(set(range(40, 1001, 40)) | {500, 1000}))
CACHE_OFF_METHOD = "nsga2_cache_off"
REF_POINT = (1.1, 1.1)
DEFAULT_RAW_DIR = Path("results/raw")
DEFAULT_EXACT_DIR = Path("results/processed/exact")
DEFAULT_OUTPUT_DIR = Path("results/processed/tiers")
DEFAULT_TABLE_DIR = Path("results/tables")
DEFAULT_FIGURE_DIR = Path("results/figures")


class TierAnalysisError(ValueError):
    """Raised when saved T17 inputs are malformed or inconsistent."""


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TierAnalysisError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise TierAnalysisError(f"{field} must be finite")
    return result


def _validate_eval_record(raw: Any, path: Path) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != {"index", "encoding", "f1", "f2"}:
        raise TierAnalysisError(f"{path}: evaluation record must contain index, encoding, f1, f2")
    index = raw["index"]
    if isinstance(index, bool) or not isinstance(index, int):
        raise TierAnalysisError(f"{path}: index must be an integer")
    encoding = raw["encoding"]
    if not is_valid(encoding) or to_index(encoding) != index:
        raise TierAnalysisError(f"{path}: encoding does not match project index {index}")
    f1 = _finite(raw["f1"], "f1")
    f2 = _finite(raw["f2"], "f2")
    if not 0.0 <= f1 <= 1.0 or f2 < 0.0:
        raise TierAnalysisError(f"{path}: objectives outside valid ranges")
    return {"index": index, "encoding": list(encoding), "f1": f1, "f2": f2}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load and validate an evaluation sidecar without interpreting missing data as zero."""
    records: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise TierAnalysisError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                try:
                    records.append(_validate_eval_record(raw, path))
                except TierAnalysisError as exc:
                    raise TierAnalysisError(f"{path}:{line_number}: {exc}") from exc
    except OSError as exc:
        raise TierAnalysisError(f"cannot read {path}: {exc}") from exc
    return records


def load_exact_front(path: Path, expected_dataset: str) -> dict[str, Any]:
    """Load an exact artifact and verify its saved cap values against its front."""
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TierAnalysisError(f"cannot read exact-front artifact {path}: {exc}") from exc
    if not isinstance(artifact, dict) or artifact.get("dataset") != expected_dataset:
        raise TierAnalysisError(f"{path}: dataset must be {expected_dataset!r}")
    rows = artifact.get("exact_front")
    caps = artifact.get("flops_caps")
    bounds = artifact.get("normalization_bounds")
    if not isinstance(rows, list) or not rows:
        raise TierAnalysisError(f"{path}: exact_front must be a non-empty list")
    if artifact.get("n_encodings") != 15625:
        raise TierAnalysisError(f"{path}: expected 15,625 evaluated encodings")
    if not isinstance(bounds, dict) or set(bounds) != {"f1_min", "f1_max", "f2_min", "f2_max"}:
        raise TierAnalysisError(f"{path}: normalization_bounds schema is invalid")
    for key, value in bounds.items():
        _finite(value, key)
    if bounds["f1_min"] >= bounds["f1_max"] or bounds["f2_min"] >= bounds["f2_max"]:
        raise TierAnalysisError(f"{path}: normalization bounds must have non-zero ranges")
    expected_caps = nearest_rank_caps(rows)
    if not isinstance(caps, list) or len(caps) != 4 or any(
        not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
        for actual, expected in zip(caps, expected_caps)
    ):
        raise TierAnalysisError(f"{path}: saved FLOPs caps do not match the documented rule")
    if artifact.get("exact_front_count") != len(rows):
        raise TierAnalysisError(f"{path}: exact_front_count does not match records")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"index", "encoding", "f1", "f2", "feasible"}:
            raise TierAnalysisError(f"{path}: malformed exact-front architecture record")
        if not isinstance(row["feasible"], bool):
            raise TierAnalysisError(f"{path}: feasibility must be boolean")
        _validate_eval_record({key: row[key] for key in ("index", "encoding", "f1", "f2")}, path)
    return artifact


def nearest_rank_caps(front: Iterable[Mapping[str, Any]]) -> list[float]:
    """Compute the protocol's four nearest-rank quartiles of distinct front FLOPs."""
    distinct = sorted({float(row["f2"]) for row in front})
    if len(distinct) < 4:
        raise TierAnalysisError("exact front has fewer than four distinct FLOPs values")
    caps = [distinct[math.ceil(k * len(distinct) / 4) - 1] for k in range(1, 5)]
    if len(set(caps)) != 4:
        raise TierAnalysisError("saved exact-front data cannot produce four distinct caps")
    return caps


def unique_architectures(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate cache-off calls by architecture and reject inconsistent repeats."""
    by_index: dict[int, dict[str, Any]] = {}
    for record in records:
        index = int(record["index"])
        old = by_index.get(index)
        if old is not None and (old["f1"] != record["f1"] or old["f2"] != record["f2"]):
            raise TierAnalysisError(f"repeated architecture index {index} has inconsistent objectives")
        if old is None:
            by_index[index] = dict(record)
    return list(by_index.values())


def nondominated_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the minimization front in O(n log n), preserving objective-tied identities."""
    groups: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for record in unique_architectures(records):
        groups.setdefault((float(record["f1"]), float(record["f2"])), []).append(record)
    front: list[dict[str, Any]] = []
    best_f2 = math.inf
    for (f1, f2), tied in sorted(groups.items()):
        if f2 < best_f2:
            front.extend(tied)
            best_f2 = f2
    return sorted(front, key=lambda row: (row["f1"], row["f2"], row["index"]))


def select_tier_candidate(records: Iterable[Mapping[str, Any]], cap: float) -> dict[str, Any] | None:
    """Select the best eligible architecture from this run's evaluated Pareto set."""
    eligible = [row for row in nondominated_records(records) if float(row["f2"]) <= float(cap)]
    return min(eligible, key=lambda row: (row["f1"], row["f2"], row["index"])) if eligible else None


def records_at_budget(records: list[dict[str, Any]], budget: int, *, count_mode: str) -> list[dict[str, Any]] | None:
    """Return the first budget units, or None when the run did not reach them."""
    if count_mode == "calls":
        return records[:budget] if len(records) >= budget else None
    if count_mode != "unique":
        raise TierAnalysisError(f"unknown count mode {count_mode!r}")
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for record in records:
        if record["index"] in seen:
            continue
        seen.add(record["index"])
        selected.append(record)
        if len(selected) == budget:
            return selected
    return None


def _nondominated_points(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    grouped = sorted(set((float(x), float(y)) for x, y in points))
    front: list[tuple[float, float]] = []
    best_y = math.inf
    for x, y in grouped:
        if y < best_y:
            front.append((x, y))
            best_y = y
    return front


def _scale(points: Iterable[tuple[float, float]], bounds: Mapping[str, float]) -> list[tuple[float, float]]:
    e_span = bounds["f1_max"] - bounds["f1_min"]
    f_span = bounds["f2_max"] - bounds["f2_min"]
    if e_span <= 0.0 or f_span <= 0.0:
        raise TierAnalysisError("objective normalization range must be positive")
    return [
        ((f1 - bounds["f1_min"]) / e_span, (f2 - bounds["f2_min"]) / f_span)
        for f1, f2 in points
    ]


def _hypervolume(points: Iterable[tuple[float, float]]) -> float:
    front = [p for p in _nondominated_points(points) if p[0] < REF_POINT[0] and p[1] < REF_POINT[1]]
    return _hv_area(front)


def _hv_area(front: list[tuple[float, float]]) -> float:
    area = 0.0
    for i, (x, y) in enumerate(front):
        next_x = front[i + 1][0] if i + 1 < len(front) else REF_POINT[0]
        area += max(0.0, next_x - x) * max(0.0, REF_POINT[1] - y)
    return area


def run_metrics(records: list[dict[str, Any]], exact: Mapping[str, Any], budget: int, *, count_mode: str) -> dict[str, Any]:
    selected = records_at_budget(records, budget, count_mode=count_mode)
    base = {"budget": budget, "count_mode": count_mode, "reached": selected is not None}
    if selected is None:
        return {**base, "hv_fraction": None, "igd": None, "front_size": None}
    bounds = exact["normalization_bounds"]
    run_front = nondominated_records(selected)
    scaled_run = _scale(((r["f1"], r["f2"]) for r in run_front), bounds)
    exact_points = sorted(set(_scale(((r["f1"], r["f2"]) for r in exact["exact_front"]), bounds)))
    exact_hv = _hypervolume(exact_points)
    if exact_hv <= 0.0:
        raise TierAnalysisError("exact-front hypervolume is not positive")
    run_hv = _hypervolume(scaled_run)
    distances = [
        min(math.hypot(ex - rx, ey - ry) for rx, ry in scaled_run)
        for ex, ey in exact_points
    ]
    return {
        **base,
        "hv_fraction": run_hv / exact_hv,
        "igd": mean(distances),
        "front_size": len({(r["f1"], r["f2"]) for r in run_front}),
    }


def _read_final_record(path: Path) -> dict[str, Any]:
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise TierAnalysisError(f"{path}: run log is empty")
        final = json.loads(lines[-1])
    except (OSError, json.JSONDecodeError) as exc:
        raise TierAnalysisError(f"cannot read final run record from {path}: {exc}") from exc
    if not isinstance(final, dict):
        raise TierAnalysisError(f"{path}: final record must be a JSON object")
    return final


def _summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "std": None, "median": None, "q1": None, "q3": None, "iqr": None}
    ordered = sorted(values)

    def percentile(p: float) -> float:
        position = (len(ordered) - 1) * p
        lo, hi = math.floor(position), math.ceil(position)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)

    q1, q3 = percentile(0.25), percentile(0.75)
    return {
        "n": len(values), "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else None,
        "median": percentile(0.5), "q1": q1, "q3": q3, "iqr": q3 - q1,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _run_manifest(raw_dir: Path, dataset: str, method: str, seed: int) -> tuple[Path, Path]:
    folder = raw_dir / dataset / method
    return folder / f"seed_{seed:02d}.jsonl", folder / f"seed_{seed:02d}.evals.jsonl"


def _load_run(raw_dir: Path, dataset: str, method: str, seed: int) -> dict[str, Any]:
    log_path, sidecar_path = _run_manifest(raw_dir, dataset, method, seed)
    item: dict[str, Any] = {
        "dataset": dataset, "method": method, "seed": seed,
        "log_path": str(log_path), "sidecar_path": str(sidecar_path),
        "status": "missing", "records": [], "n_calls": None,
        "n_unique": None, "stopped_by": None, "error": None,
    }
    if not log_path.is_file() or not sidecar_path.is_file():
        missing = [str(p) for p in (log_path, sidecar_path) if not p.is_file()]
        item["error"] = "missing input file(s): " + ", ".join(missing)
        return item
    try:
        records = load_jsonl(sidecar_path)
        final = _read_final_record(log_path)
        n_calls, n_unique = len(records), len({r["index"] for r in records})
        if final.get("n_calls") != n_calls or final.get("achieved_unique") != n_unique:
            raise TierAnalysisError(
                f"final counters do not match sidecar (calls {final.get('n_calls')} vs {n_calls}; "
                f"unique {final.get('achieved_unique')} vs {n_unique})"
            )
        if method != CACHE_OFF_METHOD and n_calls != n_unique:
            raise TierAnalysisError("cache-on sidecar contains repeated architecture evaluations")
        item.update({
            "records": records, "n_calls": n_calls, "n_unique": n_unique,
            "stopped_by": final.get("stopped_by"), "status": "loaded",
        })
    except (TierAnalysisError, KeyError, TypeError, ValueError) as exc:
        item["status"] = "invalid"
        item["error"] = str(exc)
    return item


def analyze(raw_dir: Path = DEFAULT_RAW_DIR, exact_dir: Path = DEFAULT_EXACT_DIR,
            output_dir: Path = DEFAULT_OUTPUT_DIR, table_dir: Path = DEFAULT_TABLE_DIR,
            figure_dir: Path = DEFAULT_FIGURE_DIR) -> dict[str, Any]:
    """Analyze saved runs at budgets 500/1,000 and generate tables/plots."""
    exacts = {
        dataset: load_exact_front(exact_dir / ("cifar10.json" if dataset == "cifar10" else f"{dataset}.json"), project_dataset)
        for dataset, project_dataset in DATASETS.items()
    }
    run_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    issues: list[dict[str, Any]] = []
    for dataset, methods in METHODS.items():
        actual_dirs = {p.name for p in (raw_dir / dataset).iterdir() if p.is_dir()} if (raw_dir / dataset).is_dir() else set()
        for unexpected in sorted(actual_dirs - set(methods)):
            issues.append({"type": "unexpected_method_directory", "dataset": dataset, "method": unexpected})
        for method in methods:
            for seed in SEEDS:
                run = _load_run(raw_dir, dataset, method, seed)
                run_map[(dataset, method, seed)] = run
                if run["status"] != "loaded":
                    issues.append({"type": run["status"], "dataset": dataset, "method": method,
                                   "seed": seed, "error": run["error"]})

    metric_rows: list[dict[str, Any]] = []
    tier_detail_rows: list[dict[str, Any]] = []
    candidate_inputs: dict[int, list[dict[str, Any]]] = {budget: [] for budget in BUDGETS}
    tier_summary_rows: list[dict[str, Any]] = []
    budget_status: dict[str, Any] = {}

    for dataset, methods in METHODS.items():
        exact = exacts[dataset]
        caps = [float(value) for value in exact["flops_caps"]]
        for method in methods:
            mode = "calls" if method == CACHE_OFF_METHOD else "unique"
            for seed in SEEDS:
                run = run_map[(dataset, method, seed)]
                records = run["records"] if run["status"] == "loaded" else []
                for checkpoint in CHECKPOINTS:
                    metrics = run_metrics(records, exact, checkpoint, count_mode=mode) if records else {
                        "reached": False, "hv_fraction": None, "igd": None, "front_size": None,
                    }
                    metric_rows.append({
                        "dataset": dataset, "method": method, "seed": seed,
                        "checkpoint": checkpoint, "count_mode": mode,
                        "reached": metrics["reached"], "hv_fraction": metrics["hv_fraction"],
                        "igd": metrics["igd"], "front_size": metrics["front_size"],
                        "n_calls_final": run["n_calls"], "n_unique_final": run["n_unique"],
                        "stopped_by": run["stopped_by"],
                    })

                for budget in BUDGETS:
                    at_budget = records_at_budget(records, budget, count_mode=mode) if records else None
                    if at_budget is None:
                        for tier, cap in enumerate(caps, start=1):
                            tier_detail_rows.append({
                                "dataset": dataset, "method": method, "seed": seed,
                                "budget": budget, "budget_unit": "benchmark_calls" if mode == "calls" else "unique_evaluations",
                                "tier": tier, "cap": cap,
                                "status": "missing_run" if run["status"] == "missing" else (
                                    "invalid_run" if run["status"] == "invalid" else "incomplete_budget"
                                ),
                                "architecture_index": None, "encoding": None,
                                "f1": None, "f2": None, "test_accuracy": None,
                                "stopped_by": run["stopped_by"], "n_calls_final": run["n_calls"],
                                "n_unique_final": run["n_unique"],
                            })
                        continue

                    front = nondominated_records(at_budget)
                    for tier, cap in enumerate(caps, start=1):
                        candidate = select_tier_candidate(front, cap)
                        record = {
                            "dataset": dataset, "method": method, "seed": seed,
                            "budget": budget,
                            "budget_unit": "benchmark_calls" if mode == "calls" else "unique_evaluations",
                            "tier": tier, "cap": cap,
                            "status": "selected" if candidate is not None else "no_candidate",
                            "architecture_index": candidate["index"] if candidate else None,
                            "encoding": candidate["encoding"] if candidate else None,
                            "f1": candidate["f1"] if candidate else None,
                            "f2": candidate["f2"] if candidate else None,
                            "test_accuracy": None,
                            "stopped_by": run["stopped_by"],
                            "n_calls_final": run["n_calls"], "n_unique_final": run["n_unique"],
                        }
                        tier_detail_rows.append(record)
                        t6_dataset = DATASETS[dataset]
                        if candidate is None:
                            candidate_inputs[budget].append({
                                "dataset": t6_dataset, "method": method, "seed": seed,
                                "tier": tier, "cap": cap, "status": "no_candidate",
                                "architecture_index": None, "encoding": None,
                                "validation_error": None, "flops": None,
                            })
                        else:
                            candidate_inputs[budget].append({
                                "dataset": t6_dataset, "method": method, "seed": seed,
                                "tier": tier, "cap": cap,
                                "architecture_index": candidate["index"],
                                "encoding": candidate["encoding"],
                                "validation_error": candidate["f1"], "flops": candidate["f2"],
                            })

    # Summarize only runs that reached the stated budget. Incomplete runs stay
    # visible in the separate detail file and in the incomplete counts.
    for dataset, methods in METHODS.items():
        for method in methods:
            mode = "calls" if method == CACHE_OFF_METHOD else "unique"
            for budget in BUDGETS:
                for tier in range(1, 5):
                    rows = [r for r in tier_detail_rows if r["dataset"] == dataset and r["method"] == method
                            and r["budget"] == budget and r["tier"] == tier]
                    reached = [r for r in rows if r["status"] in ("selected", "no_candidate")]
                    selected = [r for r in reached if r["status"] == "selected"]
                    f1_stats = _summarize([float(r["f1"]) for r in selected])
                    f2_stats = _summarize([float(r["f2"]) for r in selected])
                    summary = {
                        "dataset": dataset, "method": method, "budget": budget,
                        "budget_unit": "benchmark_calls" if mode == "calls" else "unique_evaluations",
                        "tier": tier, "cap": rows[0]["cap"] if rows else None,
                        "expected_seeds": len(SEEDS), "valid_seeds_reached_budget": len(reached),
                        "selected_seeds": len(selected),
                        "empty_tier_runs": sum(r["status"] == "no_candidate" for r in reached),
                        "incomplete_runs": sum(r["status"] == "incomplete_budget" for r in rows),
                        "missing_runs": sum(r["status"] == "missing_run" for r in rows),
                        "invalid_runs": sum(r["status"] == "invalid_run" for r in rows),
                        "validation_error_mean": f1_stats["mean"], "validation_error_std": f1_stats["std"],
                        "validation_error_median": f1_stats["median"], "validation_error_q1": f1_stats["q1"],
                        "validation_error_q3": f1_stats["q3"],
                        "flops_mean": f2_stats["mean"], "flops_std": f2_stats["std"],
                        "flops_median": f2_stats["median"], "flops_q1": f2_stats["q1"], "flops_q3": f2_stats["q3"],
                        "test_accuracy": None,
                    }
                    tier_summary_rows.append(summary)
                budget_rows = [r for r in tier_detail_rows if r["dataset"] == dataset and r["method"] == method and r["budget"] == budget]
                budget_status[f"{dataset}/{method}/{budget}"] = {
                    "expected_seed_runs": len(SEEDS),
                    "valid_runs_reached_budget": len({r["seed"] for r in budget_rows if r["status"] in ("selected", "no_candidate")}),
                    "incomplete_runs": [
                        {"seed": r["seed"], "n_unique": r["n_unique_final"], "n_calls": r["n_calls_final"],
                         "stopped_by": r["stopped_by"]}
                        for r in budget_rows if r["status"] == "incomplete_budget" and r["tier"] == 1
                    ],
                    "missing_or_invalid_runs": [
                        {"seed": r["seed"], "status": r["status"]}
                        for r in budget_rows if r["status"] in ("missing_run", "invalid_run") and r["tier"] == 1
                    ],
                }

    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    metric_fields = ["dataset", "method", "seed", "checkpoint", "count_mode", "reached", "hv_fraction", "igd", "front_size", "n_calls_final", "n_unique_final", "stopped_by"]
    detail_fields = ["dataset", "method", "seed", "budget", "budget_unit", "tier", "cap", "status", "architecture_index", "encoding", "f1", "f2", "test_accuracy", "stopped_by", "n_calls_final", "n_unique_final"]
    summary_fields = list(tier_summary_rows[0]) if tier_summary_rows else []
    _write_csv(output_dir / "metric_trajectories.csv", metric_rows, metric_fields)
    _write_csv(output_dir / "selected_candidates.csv", tier_detail_rows, detail_fields)
    _write_csv(output_dir / "tier_summary.csv", tier_summary_rows, summary_fields)
    for dataset in DATASETS:
        _write_csv(table_dir / f"{dataset.lower().replace('-', '_')}_flops_tiers.csv",
                   [r for r in tier_summary_rows if r["dataset"] == dataset], summary_fields)

    for budget in BUDGETS:
        payload = {
            "schema_version": 1, "budget": budget,
            "budget_unit": "benchmark_calls for nsga2_cache_off; unique_evaluations for other methods",
            "selection": "run evaluated nondominated set; lowest validation error, then FLOPs, then project index",
            "test_accuracy_used_for_selection": False,
            "candidates": candidate_inputs[budget],
            "excluded_incomplete_or_invalid": [
                {"dataset": dataset, "method": method, "seed": seed, "status": run["status"], "error": run["error"]}
                for (dataset, method, seed), run in run_map.items() if run["status"] != "loaded"
            ] + [
                {"dataset": dataset, "method": method, "seed": seed, "status": "incomplete_budget",
                 "n_unique": run_map[(dataset, method, seed)]["n_unique"],
                 "n_calls": run_map[(dataset, method, seed)]["n_calls"]}
                for dataset, methods in METHODS.items() for method in methods for seed in SEEDS
                if run_map[(dataset, method, seed)]["status"] == "loaded"
                and records_at_budget(run_map[(dataset, method, seed)]["records"], budget,
                                      count_mode="calls" if method == CACHE_OFF_METHOD else "unique") is None
            ],
        }
        (output_dir / f"selected_candidates_budget_{budget}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )

    report = {
        "schema_version": 1,
        "datasets": list(DATASETS),
        "methods_by_dataset": {key: list(value) for key, value in METHODS.items()},
        "expected_runs": sum(len(methods) for methods in METHODS.values()) * len(SEEDS),
        "loaded_run_pairs": sum(run["status"] == "loaded" for run in run_map.values()),
        "missing_run_pairs": sum(run["status"] == "missing" for run in run_map.values()),
        "invalid_run_pairs": sum(run["status"] == "invalid" for run in run_map.values()),
        "budgets": budget_status,
        "caps_by_dataset": {dataset: exacts[dataset]["flops_caps"] for dataset in DATASETS},
        "test_accuracy": "NR; no post-search test-accuracy output was present. Selection did not access test accuracy.",
        "inputs": {
            "raw_dir": str(raw_dir), "exact_dir": str(exact_dir),
            "metric_definition": "global per-dataset min-max scale; HV fraction at (1.1,1.1); IGD mean nearest exact-front distance",
        },
        "issues": issues,
        "outputs": {
            "metrics": str(output_dir / "metric_trajectories.csv"),
            "tier_details": str(output_dir / "selected_candidates.csv"),
            "tier_summary": str(output_dir / "tier_summary.csv"),
            "candidate_inputs": [str(output_dir / f"selected_candidates_budget_{b}.json") for b in BUDGETS],
            "tables": [str(table_dir / f"{d.lower().replace('-', '_')}_flops_tiers.csv") for d in DATASETS],
        },
    }

    # Verify the generated tier decisions against their source run records.
    checked_candidates = 0
    for row in tier_detail_rows:
        if row["status"] != "selected":
            continue
        run = run_map[(row["dataset"], row["method"], row["seed"])]
        mode = "calls" if row["method"] == CACHE_OFF_METHOD else "unique"
        at_budget = records_at_budget(run["records"], row["budget"], count_mode=mode)
        expected = select_tier_candidate(at_budget or [], float(row["cap"]))
        if expected is None or expected["index"] != row["architecture_index"] or float(row["f2"]) > float(row["cap"]):
            raise TierAnalysisError(
                f"tier selection validation failed for {row['dataset']}/{row['method']}/"
                f"seed {row['seed']} budget {row['budget']} tier {row['tier']}"
            )
        checked_candidates += 1

    figure_outputs: list[str] = []
    for dataset, methods in METHODS.items():
        for metric, ylabel, title_metric in (("hv_fraction", "Hypervolume fraction (higher is better)", "HV fraction"),
                                             ("igd", "IGD (lower is better)", "IGD")):
            rows = [r for r in metric_rows if r["dataset"] == dataset]
            curve_path = figure_dir / f"{dataset.lower().replace('-', '_')}_{metric}_curve.svg"
            box_path = figure_dir / f"{dataset.lower().replace('-', '_')}_{metric}_boxplots.svg"
            _write_curve_svg(curve_path, rows, methods, metric, ylabel, f"{dataset}: {title_metric} by evaluation budget")
            _write_boxplot_svg(box_path, rows, methods, metric, f"{dataset}: {title_metric} at 500 and 1,000 budget units")
            figure_outputs.extend((str(curve_path), str(box_path)))

    report["validation_checks"] = [
        {"check": "all exact-front artifacts, datasets, bounds and saved nearest-rank caps validated", "status": "passed", "count": len(exacts)},
        {"check": "expected run log and evaluation-sidecar pairs loaded and counters matched", "status": "passed" if report["loaded_run_pairs"] == report["expected_runs"] and not report["missing_run_pairs"] and not report["invalid_run_pairs"] else "needs_attention", "count": report["loaded_run_pairs"]},
        {"check": "selected architectures are from the run's budget-limited nondominated set and satisfy their cap and tie-break rule", "status": "passed", "count": checked_candidates},
        {"check": "metric trajectories have one row per expected method, seed and checkpoint", "status": "passed" if len(metric_rows) == report["expected_runs"] * len(CHECKPOINTS) else "needs_attention", "count": len(metric_rows)},
        {"check": "plots are generated from the same metric trajectory rows as the saved CSV", "status": "passed", "count": len(figure_outputs)},
        {"check": "test accuracy excluded from all tier-selection inputs", "status": "passed"},
        {"check": "post-search test-accuracy results available", "status": "pending", "reason": "No results/processed/test_accuracy report exists; selected candidate JSONs are provided for T6."},
    ]
    report["outputs"]["figures"] = figure_outputs
    report["validation_summary"] = {
        "metric_rows": len(metric_rows),
        "tier_detail_rows": len(tier_detail_rows),
        "tier_summary_rows": len(tier_summary_rows),
        "selected_candidates_verified": checked_candidates,
        "empty_tier_rows": sum(row["status"] == "no_candidate" for row in tier_detail_rows),
    }
    report_path = output_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _agg_by_method(rows: list[dict[str, Any]], method: str, metric: str) -> list[tuple[int, int, float, float, float]]:
    out = []
    for checkpoint in CHECKPOINTS:
        values = [float(r[metric]) for r in rows if r["method"] == method and r["checkpoint"] == checkpoint
                  and r["reached"] and r[metric] is not None]
        if values:
            s = _summarize(values)
            out.append((checkpoint, int(s["n"]), float(s["median"]), float(s["q1"]), float(s["q3"])))
    return out


_METHOD_LABELS = {
    "nsga2_repair": "NSGA-II · Repair",
    "nsga2_no_repair": "NSGA-II · No repair",
    "nsga2_mutation_off": "NSGA-II · Mutation off",
    "nsga2_crossover_off": "NSGA-II · Crossover off",
    "nsga2_cache_off": "NSGA-II · Cache off",
    "nsga2_diversity": "NSGA-II · Genotype diversity",
    "random_search": "Random search",
    "rea": "Regularized evolution",
    "moead": "MOEA/D",
    "zc_rank": "ZC-Rank",
}
_METHOD_COLORS = {
    "nsga2_repair": "#1769AA",
    "nsga2_no_repair": "#4587B8",
    "nsga2_mutation_off": "#65A4C8",
    "nsga2_crossover_off": "#3976A8",
    "nsga2_cache_off": "#76A9C7",
    "nsga2_diversity": "#087E8B",
    "random_search": "#E58A2B",
    "rea": "#8A5CB8",
    "moead": "#45956A",
    "zc_rank": "#C85B63",
}
_INK = "#182433"
_MUTED = "#637386"
_GRID = "#E4EAF0"
_PANEL = "#FFFFFF"
_CANVAS = "#F5F8FB"


def _method_label(method: str) -> str:
    return _METHOD_LABELS.get(method, method.replace("_", " ").title())


def _metric_label(metric: str) -> str:
    return "HV fraction · higher is better" if metric == "hv_fraction" else "IGD · lower is better"


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="100%" height="100%" fill="{_CANVAS}"/>',
        f'<text x="48" y="42" fill="{_INK}" font-size="24" font-weight="700" font-family="Arial, sans-serif">{html.escape(title)}</text>',
        f'<text x="48" y="68" fill="{_MUTED}" font-size="13" font-family="Arial, sans-serif">{html.escape(subtitle)}</text>',
    ]


def _write_curve_svg(path: Path, rows: list[dict[str, Any]], methods: tuple[str, ...], metric: str,
                     ylabel: str, title: str) -> None:
    """Write one small-multiple panel per method to keep comparisons legible."""
    columns = 2
    rows_of_panels = math.ceil(len(methods) / columns)
    width, panel_w, panel_h = 1240, 562, 190
    gap_x, gap_y, start_x, start_y = 32, 18, 48, 112
    height = start_y + rows_of_panels * panel_h + (rows_of_panels - 1) * gap_y + 74
    groups = {method: _agg_by_method(rows, method, metric) for method in methods}
    ys = [v for group in groups.values() for point in group for v in point[2:5]]
    lo, hi = (min(ys), max(ys)) if ys else (0.0, 1.0)
    pad = (hi - lo) * 0.08 if hi > lo else max(abs(lo) * 0.03, 0.01)
    ymin, ymax = lo - pad, hi + pad
    parts = _svg_header(
        width, height, title,
        f"{ylabel}  |  line: median  |  shaded band: 25th–75th percentile (IQR)",
    )
    for idx, method in enumerate(methods):
        col, row = idx % columns, idx // columns
        px, py = start_x + col * (panel_w + gap_x), start_y + row * (panel_h + gap_y)
        left, right, top, bottom = px + 54, px + panel_w - 18, py + 48, py + panel_h - 34
        color = _METHOD_COLORS.get(method, "#1769AA")
        group = groups[method]
        parts.append(f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" fill="{_PANEL}" stroke="{_GRID}"/>')
        parts.append(f'<circle cx="{px+19}" cy="{py+22}" r="5" fill="{color}"/>')
        parts.append(f'<text x="{px+32}" y="{py+27}" fill="{_INK}" font-size="14" font-weight="700" font-family="Arial, sans-serif" data-method="{html.escape(method)}">{html.escape(_method_label(method))}</text>')
        counts = {budget: next((n for cp, n, *_ in group if cp == budget), 0) for budget in (500, 1000)}
        parts.append(f'<text x="{px+panel_w-14}" y="{py+25}" text-anchor="end" fill="{_MUTED}" font-size="10" font-family="Arial, sans-serif">n at 500 / 1,000: {counts[500]} / {counts[1000]}</text>')
        x = lambda value: left + (right - left) * value / 1000
        y = lambda value: bottom - (bottom - top) * (value - ymin) / (ymax - ymin)
        for tick in range(4):
            value = ymin + (ymax - ymin) * tick / 3
            gy = y(value)
            parts.append(f'<line x1="{left}" y1="{gy:.2f}" x2="{right}" y2="{gy:.2f}" stroke="{_GRID}"/>')
            parts.append(f'<text x="{left-8}" y="{gy+3:.2f}" text-anchor="end" fill="{_MUTED}" font-size="9" font-family="Arial, sans-serif">{value:.3g}</text>')
        for checkpoint in (0, 500, 1000):
            gx = x(checkpoint)
            parts.append(f'<line x1="{gx:.2f}" y1="{top}" x2="{gx:.2f}" y2="{bottom}" stroke="{_GRID}" stroke-dasharray="3 4"/>')
            parts.append(f'<text x="{gx:.2f}" y="{bottom+17}" text-anchor="middle" fill="{_MUTED}" font-size="9" font-family="Arial, sans-serif">{checkpoint}</text>')
        if group:
            upper = " ".join(f"{x(cp):.2f},{y(q3):.2f}" for cp, _, _, _, q3 in group)
            lower = " ".join(f"{x(cp):.2f},{y(q1):.2f}" for cp, _, _, q1, _ in reversed(group))
            parts.append(f'<polygon points="{upper} {lower}" fill="{color}" opacity="0.16"/>')
            points = " ".join(f"{x(cp):.2f},{y(med):.2f}" for cp, _, med, _, _ in group)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>')
            for cp, n, med, _, _ in group:
                if cp in (500, 1000):
                    parts.append(f'<circle cx="{x(cp):.2f}" cy="{y(med):.2f}" r="4" fill="{color}" stroke="white" stroke-width="1.5"><title>{html.escape(method)}; budget={cp}; n={n}; median={med:.6g}</title></circle>')
        else:
            parts.append(f'<text x="{(left+right)/2:.2f}" y="{(top+bottom)/2:.2f}" text-anchor="middle" fill="{_MUTED}" font-size="11" font-family="Arial, sans-serif">No completed run reached these checkpoints</text>')
    parts.append(f'<text x="{width/2}" y="{height-22}" text-anchor="middle" fill="{_MUTED}" font-size="12" font-family="Arial, sans-serif">Evaluation budget (cache-off uses benchmark calls; other methods use unique evaluations)</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _write_boxplot_svg(path: Path, rows: list[dict[str, Any]], methods: tuple[str, ...], metric: str, title: str) -> None:
    """Write horizontal seed-level boxplots with readable method names and n."""
    width, panel_w, panel_gap = 1500, 690, 32
    row_h, top, bottom_pad = 42, 132, 70
    height = top + len(methods) * row_h + bottom_pad
    groups = {
        budget: {
            method: sorted(float(r[metric]) for r in rows if r["method"] == method and r["checkpoint"] == budget
                           and r["reached"] and r[metric] is not None)
            for method in methods
        }
        for budget in BUDGETS
    }
    values = [v for budget_groups in groups.values() for xs in budget_groups.values() for v in xs]
    lo, hi = (min(values), max(values)) if values else (0.0, 1.0)
    pad = (hi - lo) * 0.08 if hi > lo else max(abs(lo) * 0.03, 0.01)
    xmin, xmax = lo - pad, hi + pad
    parts = _svg_header(
        width, height, title,
        f"{_metric_label(metric)}  |  box: IQR  |  centre line: median  |  whiskers: min–max",
    )
    for panel_index, budget in enumerate(BUDGETS):
        panel_x = 42 + panel_index * (panel_w + panel_gap)
        plot_left, plot_right = panel_x + 178, panel_x + panel_w - 56
        plot_top, plot_bottom = top, top + len(methods) * row_h
        x = lambda value: plot_left + (plot_right - plot_left) * (value - xmin) / (xmax - xmin)
        parts.append(f'<rect x="{panel_x}" y="96" width="{panel_w}" height="{plot_bottom-82}" rx="10" fill="{_PANEL}" stroke="{_GRID}"/>')
        parts.append(f'<text x="{panel_x+18}" y="121" fill="{_INK}" font-size="15" font-weight="700" font-family="Arial, sans-serif">Budget {budget}</text>')
        parts.append(f'<text x="{panel_x+panel_w-18}" y="120" text-anchor="end" fill="{_MUTED}" font-size="10" font-family="Arial, sans-serif">cache-off counted in calls</text>')
        for tick in range(5):
            value = xmin + (xmax - xmin) * tick / 4
            gx = x(value)
            parts.append(f'<line x1="{gx:.2f}" y1="{plot_top-4}" x2="{gx:.2f}" y2="{plot_bottom}" stroke="{_GRID}"/>')
            parts.append(f'<text x="{gx:.2f}" y="{plot_bottom+19}" text-anchor="middle" fill="{_MUTED}" font-size="9" font-family="Arial, sans-serif">{value:.3g}</text>')
        for idx, method in enumerate(methods):
            cy = plot_top + idx * row_h + row_h / 2
            xs = groups[budget][method]
            color = _METHOD_COLORS.get(method, "#1769AA")
            label = _method_label(method)
            parts.append(f'<text x="{panel_x+14}" y="{cy+4:.2f}" fill="{_INK}" font-size="11" font-family="Arial, sans-serif" data-method="{html.escape(method)}">{html.escape(label)}</text>')
            if xs:
                q1, med, q3 = _summarize(xs)["q1"], _summarize(xs)["median"], _summarize(xs)["q3"]
                parts.append(f'<line x1="{x(xs[0]):.2f}" y1="{cy:.2f}" x2="{x(xs[-1]):.2f}" y2="{cy:.2f}" stroke="{color}" stroke-width="1.5"/>')
                parts.append(f'<line x1="{x(xs[0]):.2f}" y1="{cy-5:.2f}" x2="{x(xs[0]):.2f}" y2="{cy+5:.2f}" stroke="{color}" stroke-width="1.5"/>')
                parts.append(f'<line x1="{x(xs[-1]):.2f}" y1="{cy-5:.2f}" x2="{x(xs[-1]):.2f}" y2="{cy+5:.2f}" stroke="{color}" stroke-width="1.5"/>')
                parts.append(f'<rect x="{x(q1):.2f}" y="{cy-9:.2f}" width="{max(1, x(q3)-x(q1)):.2f}" height="18" rx="3" fill="{color}" fill-opacity="0.28" stroke="{color}" stroke-width="1.5"/>')
                parts.append(f'<line x1="{x(med):.2f}" y1="{cy-9:.2f}" x2="{x(med):.2f}" y2="{cy+9:.2f}" stroke="{_INK}" stroke-width="2.2"/>')
                n_label = f"n={len(xs)}"
            else:
                n_label = "n=0"
            parts.append(f'<text x="{panel_x+panel_w-14}" y="{cy+4:.2f}" text-anchor="end" fill="{_MUTED}" font-size="9" font-family="Arial, sans-serif">{n_label}</text>')
    parts.append(f'<text x="{width/2}" y="{height-18}" text-anchor="middle" fill="{_MUTED}" font-size="12" font-family="Arial, sans-serif">{html.escape(_metric_label(metric))}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--exact", type=Path, default=DEFAULT_EXACT_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURE_DIR)
    args = parser.parse_args(argv)
    report = analyze(args.raw, args.exact, args.out, args.tables, args.figures)
    print(f"loaded {report['loaded_run_pairs']}/{report['expected_runs']} expected run pairs")
    print(f"tier outputs and validation report written under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
