"""Process completed matched constraint runs without loading NAS-Bench-201."""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.metrics import hypervolume_2d, igd, non_dominated, scale
from experiments.prepare_constraint_comparison import ACTIVE_LEVELS, CONFIG_DIR, DEVICE, prepare, configurations
from experiments.run_constraint_comparison import config_hash, plan, validate_config
from src.analysis.paired_stats import holm_correct, paired_wilcoxon
from src.benchmark.hw_latency import HW_PATH, HWLatency
from src.representation import from_index

METRICS = ("feasible_hv", "igd", "feasibility_rate", "mean_cv_norm", "median_cv_norm",
           "max_cv_norm", "n_infeasible", "mean_feasible_latency",
           "median_feasible_latency", "best_latency")


def score(records, cap, ranges, latency=None, reference=None):
    if not records or not np.isfinite(cap) or cap <= 0:
        raise ValueError("Nonempty records and positive cap required")
    indices = [r["index"] for r in records]
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate evaluated architecture")
    objectives = np.asarray([[r["f1"], r["f2"]] for r in records], dtype=float)
    measured = np.asarray([r["latency"] for r in records], dtype=float)
    if not np.isfinite(objectives).all() or not np.isfinite(measured).all() or np.any(measured <= 0):
        raise ValueError("Invalid objective or latency")
    cv = np.maximum(0.0, measured - cap)
    for i, r in enumerate(records):
        if latency is not None and measured[i] != latency(from_index(indices[i])):
            raise ValueError("Logged latency does not match HW-NAS-Bench")
        if (not np.isclose(r["violation"], cv[i], rtol=1e-12, atol=1e-12)
                or not np.isclose(r["cv_norm"], cv[i] / cap, rtol=1e-12, atol=1e-12)
                or r["feasible"] != bool(cv[i] == 0)):
            raise ValueError("Inconsistent constraint record")
    feasible = cv == 0
    front = non_dominated(objectives[feasible])
    norm_cv = cv / cap
    result = {"feasible_hv": hypervolume_2d(scale(front, ranges)),
              "igd": None, "feasibility_rate": float(feasible.mean()),
              "mean_cv_norm": float(norm_cv.mean()), "median_cv_norm": float(np.median(norm_cv)),
              "max_cv_norm": float(norm_cv.max()), "n_infeasible": int((~feasible).sum()),
              "mean_feasible_latency": float(measured[feasible].mean()) if feasible.any() else None,
              "median_feasible_latency": float(np.median(measured[feasible])) if feasible.any() else None,
              "best_latency": float(measured.min())}
    if reference is not None and len(front):
        result["igd"] = igd(front, reference, ranges)
    return result


def paired_comparisons(rows):
    """Holm families are separate for each limit and metric, with CDP as control."""
    tests = []
    for level in ACTIVE_LEVELS:
        for metric in METRICS:
            family = []
            for method in ("penalty_0p1", "penalty_1", "penalty_10", "penalty_100"):
                control = {r["seed"]: r[metric] for r in rows if r["level"] == level and r["method"] == "cdp"}
                other = {r["seed"]: r[metric] for r in rows if r["level"] == level and r["method"] == method}
                seeds = sorted(s for s in control.keys() & other.keys()
                               if control[s] is not None and other[s] is not None)
                entry = {"level": level, "metric": metric, "comparison": f"cdp vs {method}",
                         "n_pairs": len(seeds), "seeds": seeds, "p_raw": None, "p_holm": None,
                         "significant": None, "median_cdp_minus_penalty": None}
                if seeds:
                    a = np.array([control[s] for s in seeds])
                    b = np.array([other[s] for s in seeds])
                    _, entry["p_raw"] = paired_wilcoxon(a, b)
                    entry["median_cdp_minus_penalty"] = float(np.median(a - b))
                    family.append(entry)
                tests.append(entry)
            for entry, adjusted in zip(family, holm_correct([r["p_raw"] for r in family])):
                entry["p_holm"] = float(adjusted)
                entry["significant"] = bool(adjusted < 0.05)
    return tests


def process(config_dir, hw_path, exact_path, reference_dir=None):
    audit = prepare(hw_path)
    latency = HWLatency(hw_path, dataset="cifar10-valid", device=DEVICE)
    expected = configurations(audit)
    exact = json.loads(Path(exact_path).read_text())
    if exact["dataset"] != "cifar10-valid":
        raise ValueError("Normalization artifact must be for cifar10-valid")
    ranges = exact["normalization_bounds"]
    if not (ranges["f1_max"] > ranges["f1_min"] and ranges["f2_max"] > ranges["f2_min"]):
        raise ValueError("Invalid normalization bounds")
    refs = {}
    if reference_dir:
        for level in ACTIVE_LEVELS:
            path = Path(reference_dir) / f"{level}.json"
            if not path.exists():
                continue
            ref = json.loads(path.read_text())
            cap = audit["datasets"]["cifar10-valid"]["limits"][level]
            if (ref.get("dataset") != "cifar10-valid" or ref.get("device") != DEVICE
                    or ref.get("latency_sha256") != latency.sha256 or ref.get("latency_cap") != cap
                    or ref.get("normalization_bounds") != ranges
                    or ref.get("reference_type") not in ("exact", "empirical")
                    or not ref.get("provenance") or not ref.get("front")):
                raise ValueError(f"Incompatible or undocumented reference: {path}")
            refs[level] = ref
    rows, missing, provenance, initial_hashes = [], [], None, {}
    for name, expected_cfg in expected.items():
        if expected_cfg["latency_level"] not in ACTIVE_LEVELS:
            continue
        path = Path(config_dir) / name
        cfg = json.loads(path.read_text())
        validate_config(cfg, audit)
        if cfg != expected_cfg:
            raise ValueError(f"Unexpected configuration in {path}")
        method = path.stem.removeprefix(cfg["latency_level"] + "_")
        for seed in cfg["seeds"]:
            log = Path(cfg["output_dir"]) / f"seed_{seed:02d}.jsonl"
            manifest = log.with_suffix(".manifest.json")
            sidecar = log.with_name(f"{log.stem}.evals.jsonl")
            if not any(p.exists() for p in (log, manifest, sidecar)):
                missing.append({"config": name, "seed": seed})
                continue
            if not all(p.is_file() for p in (log, manifest, sidecar)):
                raise ValueError(f"Incomplete run artifacts: {log}")
            meta = json.loads(manifest.read_text())
            if (meta["seed"] != seed or meta["config_sha256"] != config_hash(cfg)
                    or meta["latency"]["sha256"] != latency.sha256):
                raise ValueError(f"Incompatible manifest: {manifest}")
            provenance_fields = {k: v for k, v in meta.items() if k not in ("seed", "artifacts_sha256")}
            plan(cfg, provenance_fields, seeds=[seed])
            identity = (meta["benchmark_sha256"], meta["commit"], meta["working_tree_dirty"])
            if provenance is None:
                provenance = identity
            elif identity != provenance:
                raise ValueError("Mixed benchmark or code revisions across runs")
            with log.open() as stream:
                header = final = None
                for line in stream:
                    if line.strip():
                        final = json.loads(line)
                        if header is None:
                            header = final
            if (not header or header.get("seed") != seed
                    or header.get("config") != dict(cfg, seed=seed)
                    or not header.get("initial_population_hash")):
                raise ValueError(f"Invalid run header: {log}")
            initial_hash = header["initial_population_hash"]
            if initial_hashes.setdefault(seed, initial_hash) != initial_hash:
                raise ValueError(f"Initial population differs for seed {seed}")
            records = final["constraint_history"]
            if len(records) != cfg["max_unique"] or final["achieved_unique"] != len(records):
                raise ValueError(f"Incomplete constraint history: {log}")
            history = final["history"]
            if (history["index"] != [r["index"] for r in records]
                    or history["f1"] != [r["f1"] for r in records]
                    or history["f2"] != [r["f2"] for r in records]):
                raise ValueError(f"Objective history mismatch: {log}")
            ref = refs.get(cfg["latency_level"])
            values = score(records, cfg["latency_cap"], ranges, latency,
                           None if ref is None else ref["front"])
            rows.append(dict(level=cfg["latency_level"], method=method, seed=seed, **values))
    return {"normalization_bounds": ranges, "reference_point": [1.1, 1.1],
            "reference_types": {k: v["reference_type"] for k, v in refs.items()},
            "igd_note": "NR unless a documented constraint-specific reference is supplied",
            "population": "all unique evaluated architectures; CV summaries include feasible zeros",
            "provenance": provenance, "runs": rows, "missing_runs": missing,
            "paired_tests": paired_comparisons(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--hw-benchmark", type=Path, default=HW_PATH)
    parser.add_argument("--exact", type=Path, default=Path("results/processed/exact/cifar10.json"))
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/processed/constraint_comparison/edgegpu_cifar10_strict.json"))
    args = parser.parse_args()
    result = process(args.config_dir, args.hw_benchmark, args.exact, args.reference_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".part")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(f"Wrote {args.out}: {len(result['runs'])} complete, {len(result['missing_runs'])} missing")


if __name__ == "__main__":
    main()
