"""Exhaustively audit official NAS-Bench-101 identities and analyse saved runs.

The official API is loaded once in its isolated worker. Its records are streamed
to JSONL while project canonical hashes and objective values are calculated.
No model is trained and no test-accuracy metric is read.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import uuid

import numpy as np

from analysis.metrics import REF, hv_fraction, non_dominated
from src.benchmarks.nasbench101.api import load_api
from src.benchmarks.nasbench101.encoding import encode
from src.benchmarks.nasbench101.flops import network_flops
from src.benchmarks.nasbench101.hashing import canonical_form, canonical_hash_from_form
from src.benchmarks.nasbench101.validity import is_valid

EXPECTED_ARCHITECTURES = 423_624


def objective_front_vectors(points):
    """Return unique nondominated objective vectors for minimization."""
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(values).all():
        raise ValueError("objective points must be finite")
    unique = np.unique(values, axis=0)
    front = non_dominated(unique)
    dominated = np.zeros(len(unique), dtype=bool)
    for candidate in front:
        dominated |= np.all(candidate <= unique, axis=1) & np.any(candidate < unique, axis=1)
    front_keys = {tuple(x) for x in front}
    front_mask = np.array([tuple(point) in front_keys for point in unique])
    if not np.all(dominated | front_mask):
        raise AssertionError("an excluded objective vector is not dominated by the exact front")
    for i, candidate in enumerate(front):
        if np.any(np.all(front <= candidate, axis=1) & np.any(front < candidate, axis=1)):
            raise AssertionError("a dominated objective vector was retained on the exact front")
    return front


def normalization_bounds(points):
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("normalization requires a nonempty finite objective dataset")
    low, high = values.min(axis=0), values.max(axis=0)
    if np.any(high <= low):
        raise ValueError("each objective must have a nonzero global range")
    return {
        "f1_min": float(low[0]), "f1_max": float(high[0]),
        "f2_min": float(low[1]), "f2_max": float(high[1]),
    }


def retain_front_architectures(rows, front_vectors):
    """Keep every architecture whose objective vector is nondominated."""
    keys = {tuple(map(float, point)) for point in np.asarray(front_vectors).reshape(-1, 2)}
    return [row for row in rows if (float(row["f1"]), float(row["f2"])) in keys]


def audit_identity_rows(rows):
    """Audit one-to-one official/project identities from row dictionaries."""
    official_seen = set()
    project_to_official = {}
    mismatches = []
    matching = 0
    count = 0
    for row in rows:
        count += 1
        official = row["official_hash"]
        api_hash = row["api_hash"]
        project = row["project_hash"]
        reasons = []
        if official != api_hash:
            reasons.append("stored_official_hash_differs_from_ModelSpec_hash")
        if official in official_seen:
            reasons.append("duplicate_official_hash")
        if project in project_to_official and project_to_official[project] != official:
            reasons.append("project_hash_collision_across_official_hashes")
        if not row.get("official_valid", False):
            reasons.append("official_api_reports_invalid")
        official_seen.add(official)
        project_to_official.setdefault(project, official)
        if reasons:
            mismatches.append({"official_hash": official, "project_hash": project,
                               "reasons": reasons})
        else:
            matching += 1
    return {
        "enumerated_records": count,
        "unique_official_hashes": len(official_seen),
        "unique_project_hashes": len(project_to_official),
        "matching_identities": matching,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _dataset_checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_output_dir(root):
    path = Path(root) / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                         + "-" + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def _enumerate(api, network, objective_path, mismatch_path):
    points = np.empty((EXPECTED_ARCHITECTURES, 2), dtype=np.float64)
    project_to_official = {}
    official_seen = set()
    repeat_counts = {}
    mismatch_count = 0
    count = 0
    with objective_path.with_name(objective_path.name + ".tmp").open("w", encoding="utf-8") as output, \
         mismatch_path.with_name(mismatch_path.name + ".tmp").open("w", encoding="utf-8") as mismatches:
        for row in api.iter_records():
            index = count
            if count >= EXPECTED_ARCHITECTURES:
                raise ValueError("official API enumerated more records than expected")
            graph = encode(row["matrix"], row["ops"])
            form = canonical_form(graph)
            project_hash = canonical_hash_from_form(form)
            repeats = [float(x) for x in row["validation_repeats"]]
            reasons = []
            if row["official_hash"] != row["api_hash"]:
                reasons.append("stored_official_hash_differs_from_ModelSpec_hash")
            if row["official_hash"] in official_seen:
                reasons.append("duplicate_official_hash")
            prior = project_to_official.get(project_hash)
            if prior is not None and prior != row["official_hash"]:
                reasons.append("project_hash_collision_across_official_hashes")
            if not row["official_valid"]:
                reasons.append("official_api_reports_invalid")
            if not repeats or any(not np.isfinite(x) or not 0 <= x <= 1 for x in repeats):
                reasons.append("missing_or_invalid_epoch_108_validation_repeat")
            if reasons:
                mismatches.write(json.dumps({"index": index,
                    "official_hash": row["official_hash"], "project_hash": project_hash,
                    "reasons": reasons}, allow_nan=False) + "\n")
                mismatch_count += 1
            official_seen.add(row["official_hash"])
            project_to_official.setdefault(project_hash, row["official_hash"])
            repeat_counts[len(repeats)] = repeat_counts.get(len(repeats), 0) + 1
            if not repeats or any(not np.isfinite(x) or not 0 <= x <= 1 for x in repeats):
                count += 1
                continue
            accuracy = statistics.mean(repeats)
            f1 = 1.0 - accuracy
            f2 = network_flops(graph, **network)
            if not np.isfinite(f1) or not np.isfinite(f2):
                mismatches.write(json.dumps({"index": index,
                    "official_hash": row["official_hash"], "project_hash": project_hash,
                    "reasons": ["non_finite_objective"]}) + "\n")
                mismatch_count += 1
                count += 1
                continue
            points[count] = (f1, f2)
            output.write(json.dumps({
                "enumeration_index": index,
                "official_hash": row["official_hash"],
                "api_hash": row["api_hash"],
                "project_hash": project_hash,
                "project_canonical_form": {
                    "ops": list(form[0]), "adjacency_flat": list(form[1])
                },
                "graph": {"matrix": row["matrix"], "ops": row["ops"]},
                "validation_repeats": repeats,
                "n_trials": len(repeats),
                "mean_validation_accuracy": accuracy,
                "f1": f1,
                "f2": f2,
            }, separators=(",", ":"), allow_nan=False) + "\n")
            count += 1
            if count % 25_000 == 0:
                print(f"Enumerated {count}/{EXPECTED_ARCHITECTURES}", flush=True)
        output.flush()
        os.fsync(output.fileno())
        mismatches.flush()
        os.fsync(mismatches.fileno())
    os.replace(mismatch_path.with_name(mismatch_path.name + ".tmp"), mismatch_path)
    if count != EXPECTED_ARCHITECTURES:
        os.replace(objective_path.with_name(objective_path.name + ".tmp"),
                   objective_path.with_name("partial_objectives.jsonl"))
        raise ValueError(f"enumerated {count}, expected {EXPECTED_ARCHITECTURES}")
    if mismatch_count:
        os.replace(objective_path.with_name(objective_path.name + ".tmp"),
                   objective_path.with_name("partial_objectives.jsonl"))
        raise ValueError(f"found {mismatch_count} identity/record mismatches; see {mismatch_path}")
    os.replace(objective_path.with_name(objective_path.name + ".tmp"), objective_path)
    audit = {
        "expected_architectures": EXPECTED_ARCHITECTURES,
        "enumerated_architectures": count,
        "unique_official_hashes": len(official_seen),
        "unique_project_hashes": len(project_to_official),
        "matching_identities": count - mismatch_count,
        "mismatches": mismatch_count,
        "validation_repeat_counts": {str(k): v for k, v in sorted(repeat_counts.items())},
    }
    return points, audit


def _read_objectives(path):
    for line in Path(path).open(encoding="utf-8"):
        yield json.loads(line)


def _make_front(objective_path, points, bounds, root, dataset_checksum, worker_environment,
                network, flops_convention):
    front_vectors = objective_front_vectors(points)
    front_records = retain_front_architectures(_read_objectives(objective_path), front_vectors)
    artifact = {
        "benchmark": "NAS-Bench-101",
        "dataset": "cifar10",
        "epochs": 108,
        "dataset_sha256": dataset_checksum,
        "official_api_environment": worker_environment,
        "evaluated_architectures": EXPECTED_ARCHITECTURES,
        "exact_front_objective_vectors": int(len(front_vectors)),
        "exact_front_architectures": int(len(front_records)),
        "objective_definitions": {
            "f1": "1 - mean of all epoch-108 final_validation_accuracy repeats",
            "f2": "network_flops from src/benchmarks/nasbench101/flops.py",
            "minimized": ["f1", "f2"],
        },
        "network": network,
        "flops_convention": flops_convention,
        "normalization": {
            "method": "min-max over all 423624 official unique architectures",
            "bounds": bounds,
        },
        "exact_front_scope": "official NAS-Bench-101 unique architecture records with the project's calculated FLOPs convention",
        "exact_front": front_records,
    }
    _atomic_json(root / "exact_reference_front.json", artifact)
    return front_vectors, artifact


def _hypervolume(run_dir, front_vectors, bounds, output_dir):
    raw_paths = sorted((Path(run_dir) / "raw").glob("seed_*.json"))
    expected_seeds = set(range(30))
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in raw_paths]
    actual_seeds = {int(run["seed"]) for run in runs}
    if len(runs) != 30 or actual_seeds != expected_seeds:
        raise ValueError("experiment input must contain exactly seeds 0 through 29")
    values = []
    for run in sorted(runs, key=lambda x: x["seed"]):
        if run["status"] != "complete" or len(run["evaluations"]) != 1000:
            raise ValueError(f"seed {run['seed']} is incomplete or below the 1000-evaluation budget")
        points = np.asarray([[row["f1"], row["f2"]] for row in run["evaluations"]], dtype=float)
        front = objective_front_vectors(points)
        fraction = hv_fraction(front, front_vectors, bounds, ref=REF)
        values.append({"seed": run["seed"], "n_unique": len(points),
                       "run_front_vectors": len(front), "hv_fraction": fraction})
    hv = np.asarray([row["hv_fraction"] for row in values], dtype=float)
    summary = {
        "n": len(hv), "mean": float(hv.mean()), "std": float(hv.std(ddof=1)),
        "median": float(np.median(hv)), "q1": float(np.quantile(hv, .25)),
        "q3": float(np.quantile(hv, .75)), "min": float(hv.min()),
        "max": float(hv.max()),
    }
    report = {
        "method": "HV(run nondominated evaluated points) / HV(exact front)",
        "normalization": "global min-max bounds over all official architectures",
        "normalization_bounds": bounds,
        "reference_point_scaled": list(REF),
        "reference_point_source": "docs/protocol.md Section 6, shared analysis.metrics.REF",
        "exact_front_objective_vectors": len(front_vectors),
        "seeds": values,
        "aggregate": summary,
    }
    _atomic_json(output_dir / "hypervolume.json", report)
    _write_csv(output_dir / "hypervolume_by_seed.csv", values,
               ["seed", "n_unique", "run_front_vectors", "hv_fraction"])
    _write_csv(output_dir / "hypervolume_summary.csv", [summary],
               ["n", "mean", "std", "median", "q1", "q3", "min", "max"])
    from src.benchmarks.nasbench101.plots import variability_plot
    (output_dir / "figures").mkdir(exist_ok=True)
    variability_plot(output_dir / "figures/hypervolume_fraction.svg", hv.tolist(),
                     "NAS-Bench-101 hypervolume fraction across 30 seeds")
    return report


def run(benchmark, run_dir, output_root, config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    dataset = Path(benchmark)
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    output = _unique_output_dir(output_root)
    objective_path = output / "all_objectives.jsonl"
    mismatch_path = output / "hash_mismatches.jsonl"
    api, _ = load_api(dataset)
    worker_environment = getattr(api, "environment", {})
    try:
        points, audit = _enumerate(api, config["network"], objective_path, mismatch_path)
    finally:
        close = getattr(api, "close", None)
        if close:
            close()
    bounds = normalization_bounds(points)
    checksum = _dataset_checksum(dataset)
    front_vectors, front = _make_front(
        objective_path, points, bounds, output, checksum, worker_environment,
        config["network"], config["flops_convention"]
    )
    audit.update({"benchmark_file": str(dataset), "dataset_sha256": checksum,
                  "normalization_bounds": bounds,
                  "exact_front_objective_vectors": len(front_vectors),
                  "exact_front_architectures": front["exact_front_architectures"]})
    _atomic_json(output / "canonical_hash_audit.json", audit)
    hypervolume = _hypervolume(run_dir, front_vectors, bounds, output)
    scatter = [[float(row["f1"]), float(row["f2"])] for row in front["exact_front"]]
    from src.benchmarks.nasbench101.plots import line_plot
    line_plot(output / "figures/exact_pareto_front.svg", [scatter],
              "Validation error", "Calculated network FLOPs", points_only=True)
    print(json.dumps({"output_dir": str(output), "audit": audit,
                      "hypervolume": hypervolume["aggregate"]}, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="completed 30-seed NAS-Bench-101 experiment directory")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/nasbench101/nsga2_repair.json"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("results/nasbench101/exhaustive"))
    args = parser.parse_args()
    run(args.benchmark, args.run_dir, args.output_root, args.config)


if __name__ == "__main__":
    main()
