"""Validate and summarize completed matched HashOn/HashOff run logs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np

from analysis.metrics import hv_fraction, igd, load_exact, non_dominated
from src.analysis.paired_stats import holm_correct, paired_effects, paired_wilcoxon
from src.representation import from_index, to_index

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "results/hash_comparison"
DEFAULT_EXACT = ROOT / "results/processed/exact/cifar10.json"
SEEDS = tuple(range(30))
COUNTERS = (
    "raw_proposals", "unique_evaluations", "repeated_proposals",
    "encoding_duplicates", "canonical_equivalence_detections", "cache_hits",
    "unique_graph_evaluations", "benchmark_calls", "equivalent_reevaluations",
    "refused_at_budget", "refused_at_raw_cap", "failed_mutations",
)


def _read_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    result = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path}:{number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"expected a JSON object in {path}:{number}")
            result.append(value)
    return result


def _one_run(root: Path, variant: str, seed: int, exact, ranges) -> dict:
    path = root / variant / "run_logs" / f"seed_{seed:02d}.jsonl"
    sidecar = path.with_name(f"{path.stem}.evals.jsonl")
    records = _read_records(path)
    header = next((row for row in records if "initial_population" in row and "config" in row), None)
    final = next((row for row in reversed(records) if "history" in row), None)
    summary = next((row for row in reversed(records) if row.get("hash_comparison_run_summary")), None)
    base = {"variant": variant, "dataset": "cifar10-valid", "hp": "12",
            "seed": seed, "status": "missing", "run_log": str(path)}
    if not records:
        return base
    if header is None or final is None or summary is None or not sidecar.is_file():
        return {**base, "status": "incomplete"}
    config = header["config"]
    if header.get("mutation_operator") != "standard":
        return {**base, "status": "invalid_mutation_operator"}
    if header.get("seed") != seed or summary.get("seed") != seed:
        return {**base, "status": "invalid_seed"}
    if len(header["initial_population"]) != 40:
        return {**base, "status": "invalid_initial_population"}
    archive = final.get("archive")
    if not isinstance(archive, dict):
        return {**base, "status": "missing_counters"}
    history = final.get("history", {})
    if not isinstance(history, dict) or not (
        len(history.get("index", [])) == len(history.get("f1", [])) == len(history.get("f2", []))
    ):
        return {**base, "status": "invalid_history"}
    if (len(history["index"]) != 1000 or len(set(history["index"])) != 1000
            or history["index"][:40] != header["initial_population"]
            or not np.isfinite(np.asarray([history["f1"], history["f2"]], dtype=float)).all()):
        return {**base, "status": "incomplete_or_invalid_history"}
    sidecar_rows = _read_records(sidecar)
    if len(sidecar_rows) != len(history["index"]):
        return {**base, "status": "sidecar_length_mismatch"}
    for i, (row, index, f1, f2) in enumerate(zip(
        sidecar_rows, history["index"], history["f1"], history["f2"]
    )):
        if (row.get("index") != index or tuple(row.get("encoding", ())) != from_index(int(index))
                or float(row.get("f1", float("nan"))) != float(f1)
                or float(row.get("f2", float("nan"))) != float(f2)):
            return {**base, "status": f"sidecar_mismatch_at_{i}"}
    points = list(zip(history["f1"], history["f2"]))
    complete = (
        final.get("stopped_by") == "max_unique"
        and int(final.get("achieved_unique", -1)) == 1000
        and int(archive.get("unique_evaluations", -1)) == 1000
        and int(archive.get("benchmark_calls", -1)) == 1000
        and int(final.get("n_calls", -1)) == 1000
        and len(points) > 0
    )
    if not complete:
        status = "incomplete_budget"
        hv = igd_value = None
    else:
        front = non_dominated(points)
        hv = hv_fraction(front, exact, ranges)
        igd_value = igd(front, exact, ranges)
        status = "complete"
    return {
        **base, "status": status, "initial_population": header["initial_population"],
        "config": config, "mutation_operator": header.get("mutation_operator"),
        "runtime_seconds": summary.get("runtime_seconds"),
        "hv_fraction": hv, "igd": igd_value,
        "stopped_by": final.get("stopped_by"), "achieved_unique": final.get("achieved_unique"),
        "total_proposals": final.get("total_proposals"),
        "history_entries": len(points), "archive": archive,
    }


def _mean_sd(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def analyze(root: Path = DEFAULT_ROOT, exact_path: Path = DEFAULT_EXACT) -> dict:
    exact, ranges = load_exact(exact_path)
    experiment_config_path = root / "experiment_config.json"
    if not experiment_config_path.is_file():
        raise FileNotFoundError(f"experiment configuration is missing: {experiment_config_path}")
    experiment_config = json.loads(experiment_config_path.read_text(encoding="utf-8"))
    if (experiment_config.get("dataset") != "cifar10-valid"
            or experiment_config.get("hp") != "12"
            or experiment_config.get("benchmark_file") != "data/NAS-Bench-201-v1_1-096897.pth"):
        raise ValueError("experiment metadata does not describe the agreed CIFAR-10 hp=12 run")
    expected_common = {
        "variant": "main", "mu": 40, "lam": 40, "max_generations": 24,
        "dataset": "cifar10-valid", "benchmark_hp": "12",
        "benchmark_file": "data/NAS-Bench-201-v1_1-096897.pth",
        "max_unique": 1000, "max_proposals": 10000, "pc": 0.9,
        "pm": 1 / 6, "mutation_enabled": True, "mutation_operator": "standard",
        "retain_proposal_encoding": True,
        "repair_enabled": True, "cache_enabled": True, "class_wrapper": True,
        "representative_rule": "min_encoding",
    }
    arms = experiment_config.get("arms", {})
    if set(arms) != {"hash_off", "hash_on"}:
        raise ValueError("experiment metadata must contain exactly HashOff and HashOn arms")
    for name, arm in arms.items():
        for key, expected in expected_common.items():
            if arm.get(key) != expected:
                raise ValueError(f"{name} config has unexpected {key}: {arm.get(key)!r}")
        if arm.get("seeds") != list(SEEDS):
            raise ValueError(f"{name} config does not contain seeds 0–29")
        if arm.get("hash_dedup") != (name == "hash_on"):
            raise ValueError(f"{name} config has an incorrect hash_dedup setting")
    runs = {variant: [_one_run(root, variant, seed, exact, ranges) for seed in SEEDS]
            for variant in ("hash_off", "hash_on")}
    for variant in runs:
        arm = arms[variant]
        for run in runs[variant]:
            if run.get("config") is None:
                continue
            expected_run_config = {
                key: value for key, value in arm.items()
                if key != "seeds"
            }
            expected_run_config["seed"] = run["seed"]
            if run["config"] != expected_run_config:
                run["status"] = "incompatible_config"

    paired_settings = []
    initial_mismatches = []
    for seed in SEEDS:
        off, on = runs["hash_off"][seed], runs["hash_on"][seed]
        populations = [r["initial_population"] for r in (off, on) if "initial_population" in r]
        if len(populations) == 2 and populations[0] != populations[1]:
            initial_mismatches.append(seed)
        initial_path = root / "initial_populations" / f"seed_{seed:02d}.json"
        if populations:
            if not initial_path.is_file():
                initial_mismatches.append(seed)
            else:
                shared = json.loads(initial_path.read_text(encoding="utf-8"))
                if shared.get("seed") != seed:
                    initial_mismatches.append(seed)
                else:
                    expected_indices = [to_index(tuple(row)) for row in shared.get("encodings", [])]
                    if any(population != expected_indices for population in populations):
                        initial_mismatches.append(seed)
        if off.get("config") and on.get("config"):
            keys = (set(off["config"]) | set(on["config"])) - {"hash_dedup"}
            if any(off["config"].get(key) != on["config"].get(key) for key in keys):
                paired_settings.append(seed)
    if initial_mismatches or paired_settings:
        raise ValueError(f"paired-run mismatch: initial populations={initial_mismatches}, settings={paired_settings}")

    result_rows = []
    for variant in ("hash_off", "hash_on"):
        for run in runs[variant]:
            row = {key: run.get(key) for key in (
                "variant", "dataset", "hp", "seed", "status", "runtime_seconds", "hv_fraction", "igd",
                "stopped_by", "achieved_unique", "total_proposals", "history_entries", "run_log",
            )}
            row["config_json"] = json.dumps(run.get("config"), sort_keys=True) if run.get("config") else None
            archive = run.get("archive") or {}
            row.update({key: archive.get(key) for key in COUNTERS})
            result_rows.append(row)

    summary_rows = []
    for variant in ("hash_off", "hash_on"):
        complete = [run for run in runs[variant] if run["status"] == "complete"]
        row = {"variant": variant, "expected_seeds": 30, "completed_seeds": len(complete),
               "missing_or_incomplete_seeds": ";".join(str(r["seed"]) for r in runs[variant]
                                                        if r["status"] != "complete")}
        values_by_name = {"runtime_seconds": [r["runtime_seconds"] for r in complete],
                          "hv_fraction": [r["hv_fraction"] for r in complete],
                          "igd": [r["igd"] for r in complete]}
        for name in COUNTERS:
            values_by_name[name] = [r["archive"].get(name) for r in complete]
        for name, values in values_by_name.items():
            mean, sd = _mean_sd(values)
            row[f"{name}_mean"] = mean
            row[f"{name}_sd"] = sd
            finite = [float(value) for value in values if value is not None]
            row[f"{name}_median"] = statistics.median(finite) if finite else None
            row[f"{name}_q1"] = float(np.percentile(finite, 25)) if finite else None
            row[f"{name}_q3"] = float(np.percentile(finite, 75)) if finite else None
        summary_rows.append(row)

    matched = [seed for seed in SEEDS if all(runs[v][seed]["status"] == "complete"
                                              for v in ("hash_off", "hash_on"))]
    test_fields = ("benchmark_calls", "unique_graph_evaluations", "repeated_proposals",
                   "encoding_duplicates", "canonical_equivalence_detections", "cache_hits",
                   "runtime_seconds", "hv_fraction", "igd")
    raw_tests = []
    for field in test_fields:
        a, b = [], []
        for seed in matched:
            off, on = runs["hash_off"][seed], runs["hash_on"][seed]
            a.append(off["archive"].get(field) if field in COUNTERS else off.get(field))
            b.append(on["archive"].get(field) if field in COUNTERS else on.get(field))
        if matched:
            n_nonzero, median_difference, effect = paired_effects(b, a)  # HashOn - HashOff
            statistic, p_value = paired_wilcoxon(b, a)
        else:
            n_nonzero, median_difference, effect, statistic, p_value = 0, None, None, None, None
        raw_tests.append({"metric": field, "n_pairs": len(matched), "n_nonzero_pairs": n_nonzero,
                          "median_paired_difference_hashon_minus_hashoff": median_difference,
                          "rank_biserial_hashon_minus_hashoff": effect,
                          "wilcoxon_statistic": statistic, "p_value": p_value})
    valid_p = [row["p_value"] for row in raw_tests if row["p_value"] is not None]
    corrected = iter(holm_correct(valid_p))
    for row in raw_tests:
        row["holm_adjusted_p_value"] = next(corrected) if row["p_value"] is not None else None

    root.mkdir(parents=True, exist_ok=True)
    with (root / "run_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result_rows[0]))
        writer.writeheader(); writer.writerows(result_rows)
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)
    report = {
        "dataset": "cifar10-valid", "benchmark": "NAS-Bench-201", "hp": "12",
        "expected_seeds": list(SEEDS), "matched_complete_pairs": matched,
        "matched_pair_count": len(matched), "all_60_complete": len(matched) == 30,
        "normalization_bounds": ranges, "reference_point": [1.1, 1.1],
        "experiment_config": experiment_config,
        "per_run_counters": {
            variant: {str(run["seed"]): run.get("archive") for run in runs[variant]}
            for variant in runs
        },
        "comparison_direction": "HashOn minus HashOff",
        "paired_tests": raw_tests, "run_status": {v: [r["status"] for r in runs[v]] for v in runs},
    }
    (root / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--exact-front", type=Path, default=DEFAULT_EXACT)
    args = parser.parse_args()
    report = analyze(args.output_root, args.exact_front)
    print(f"matched_complete_pairs={report['matched_pair_count']}/30")
    print(f"results={args.output_root / 'run_results.csv'}")
    print(f"summary={args.output_root / 'summary.csv'}")
    print(f"statistics={args.output_root / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
