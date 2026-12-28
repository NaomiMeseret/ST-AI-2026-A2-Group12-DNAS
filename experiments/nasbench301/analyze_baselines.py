"""Analyze NB301 NSGA-II, distinct random search, and REA at fixed checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.nasbench301.analyze_results import HV_REFERENCE_POINT, hypervolume_fraction, pareto
from src.analysis.paired_stats import holm_correct

SEEDS = tuple(range(30))
CHECKPOINTS = (100, 500, 1000)
METHODS = ("NSGA-II", "RS", "REA")
OUT = ROOT / "results/nasbench301/processed"


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_nsga_history() -> dict[int, list[dict]]:
    path = OUT / "evaluation_history.csv"
    result = {seed: [] for seed in SEEDS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["config"] == "nsga2_main":
                seed = int(row["seed"])
                result[seed].append({
                    "encoding": json.loads(row["encoding"]),
                    "f1": float(row["validation_error"]),
                    "f2": float(row["flops_millions"]),
                })
    for seed, records in result.items():
        if len(records) != 1000:
            raise ValueError(f"existing NSGA-II seed {seed} has {len(records)} saved evaluations")
    return result


def _read_sidecar(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if len(records) != 1000:
        raise ValueError(f"{path} has {len(records)} evaluations, expected 1000")
    encodings = [tuple(r["encoding"]) for r in records]
    if len(set(encodings)) != len(encodings):
        raise ValueError(f"{path} contains repeated encodings in evaluation sidecar")
    return [{"encoding": list(r["encoding"]), "f1": float(r["f1"]), "f2": float(r["f2"])}
            for r in records]


def _hv(records: list[dict], n: int) -> float:
    points = [(r["f1"], r["f2"]) for r in records[:n]]
    if len(points) != n:
        raise ValueError(f"checkpoint {n} has only {len(points)} evaluations")
    # A point outside the fixed reference rectangle contributes no dominated
    # area. The existing NSGA-II summaries contain only in-reference points;
    # RS/REA can sample worse validation errors, so drop those points before
    # calling the shared strict HV routine.
    ref_error, ref_flops = HV_REFERENCE_POINT
    in_reference = [(error, flops) for error, flops in points
                    if error < ref_error and flops < ref_flops]
    return hypervolume_fraction(in_reference)


def analyze(raw_root: Path = ROOT / "results/nasbench301/raw") -> dict:
    nsga = _read_nsga_history()
    runs: dict[str, dict[int, list[dict]]] = {"NSGA-II": nsga, "RS": {}, "REA": {}}
    runtimes: dict[tuple[str, int], float | str] = {}
    counters: dict[tuple[str, int], dict] = {}
    for method, folder in (("RS", "random_search"), ("REA", "rea")):
        for seed in SEEDS:
            log_path = raw_root / folder / f"seed_{seed:02d}.jsonl"
            sidecar_path = raw_root / folder / f"seed_{seed:02d}.evals.jsonl"
            if not log_path.is_file() or not sidecar_path.is_file():
                raise FileNotFoundError(f"Missing completed {method} artifacts for seed {seed}")
            log_records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
                           if line.strip()]
            final = next((r for r in reversed(log_records) if "achieved_unique" in r), None)
            if final is None or final.get("stopped_by") != "max_unique":
                raise ValueError(f"{method} seed {seed} has no completed max_unique record")
            archive = final.get("archive") or final.get("archive_counters")
            if archive is None:
                audit = next((r for r in reversed(log_records) if r.get("record_type") == "run_audit"), None)
                archive = None if audit is None else audit.get("archive_counters")
            if archive is None:
                raise ValueError(f"{method} seed {seed} has no wrapper counters")
            if not (final["achieved_unique"] == final["n_calls"] == 1000
                    and archive["unique_evaluations"] == archive["benchmark_calls"] == 1000
                    and archive["raw_proposals"] == archive["unique_evaluations"] + archive["repeated_proposals"]
                    and archive["refused_at_budget"] == 0 and not archive["raw_cap_hit"]):
                raise ValueError(f"{method} seed {seed} violates required accounting: {archive}")
            records = _read_sidecar(sidecar_path)
            if len(records) != final["n_calls"]:
                raise ValueError(f"{method} seed {seed} sidecar length differs from n_calls")
            runs[method][seed] = records
            counters[(method, seed)] = archive
            runtime = final.get("runtime_seconds")
            if runtime is None:
                audit = next((r for r in reversed(log_records) if r.get("record_type") == "run_audit"), None)
                runtime = None if audit is None else audit.get("runtime_seconds")
            runtimes[(method, seed)] = "" if runtime is None else float(runtime)

    per_seed = []
    fronts = []
    hv_by_method: dict[str, dict[int, float]] = {m: {} for m in METHODS}
    for method in METHODS:
        for seed in SEEDS:
            records = runs[method][seed]
            values = {n: _hv(records, n) for n in CHECKPOINTS}
            hv_by_method[method][seed] = values[1000]
            front = pareto([(r["f1"], r["f2"]) for r in records])
            front_set = set(front)
            for evaluation, record in enumerate(records, 1):
                if (record["f1"], record["f2"]) in front_set:
                    fronts.append({"method": method, "seed": seed,
                                   "evaluation": evaluation,
                                   "validation_error": record["f1"],
                                   "flops_millions": record["f2"],
                                   "encoding": json.dumps(record["encoding"], separators=(",", ":"))})
            per_seed.append({"method": method, "seed": seed,
                             "hv_100": values[100], "hv_500": values[500],
                             "hv_1000": values[1000], "final_front_size": len(front),
                             "unique_evaluations": len(records),
                             "runtime_seconds": ("" if method == "NSGA-II"
                                                 else runtimes[(method, seed)])})

    nsga_values = np.asarray([hv_by_method["NSGA-II"][s] for s in SEEDS], dtype=float)
    nsga_mean = float(nsga_values.mean())
    nsga_sd = float(nsga_values.std(ddof=1))
    if round(nsga_mean, 4) != 0.2882 or round(nsga_sd, 4) != 0.0055:
        raise RuntimeError(
            "NSGA-II NB301 sanity gate failed: "
            f"mean={nsga_mean:.10f}, sample_sd={nsga_sd:.10f}; "
            "expected 0.2882 +/- 0.0055. Refusing to write comparison outputs."
        )

    summary = []
    for method in METHODS:
        values = np.asarray([hv_by_method[method][s] for s in SEEDS], dtype=float)
        summary.append({"method": method, "n_seeds": len(values),
                        "mean_hv_1000": float(values.mean()),
                        "sample_sd_hv_1000": float(values.std(ddof=1)),
                        "mean_plus_minus_sd": f"{values.mean():.10f} ± {values.std(ddof=1):.10f}"})

    tests = []
    raw_ps = []
    for baseline in ("RS", "REA"):
        a = np.asarray([hv_by_method["NSGA-II"][s] for s in SEEDS])
        b = np.asarray([hv_by_method[baseline][s] for s in SEEDS])
        diff = a - b
        if np.all(diff == 0):
            statistic, p = 0.0, 1.0
        else:
            result = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
            statistic, p = float(result.statistic), float(result.pvalue)
        raw_ps.append(p)
        tests.append({"comparison": f"NSGA-II vs {baseline}", "n_pairs": 30,
                      "wilcoxon_W": statistic, "p_raw": p,
                      "nsga2_wins": int(np.sum(diff > 0)),
                      "ties": int(np.sum(diff == 0)),
                      "nsga2_losses": int(np.sum(diff < 0))})
    adjusted = holm_correct(raw_ps)
    for row, p in zip(tests, adjusted):
        row["p_holm"] = float(p)

    outputs = {
        "baseline_comparison_per_seed.csv": (per_seed,
            ["method", "seed", "hv_100", "hv_500", "hv_1000", "final_front_size",
             "unique_evaluations", "runtime_seconds"]),
        "baseline_comparison_summary.csv": (summary,
            ["method", "n_seeds", "mean_hv_1000", "sample_sd_hv_1000", "mean_plus_minus_sd"]),
        "baseline_comparison_paired_tests.csv": (tests,
            ["comparison", "n_pairs", "wilcoxon_W", "p_raw", "p_holm",
             "nsga2_wins", "ties", "nsga2_losses"]),
        "baseline_comparison_final_fronts.csv": (fronts,
            ["method", "seed", "evaluation", "validation_error", "flops_millions", "encoding"]),
    }
    collisions = [str(OUT / name) for name in outputs if (OUT / name).exists()]
    note_path = OUT / "baseline_comparison_note.md"
    if note_path.exists():
        collisions.append(str(note_path))
    if collisions:
        raise FileExistsError("Refusing to overwrite analysis outputs: " + ", ".join(collisions))
    for name, (rows, fields) in outputs.items():
        _write_csv(OUT / name, rows, fields)
    note_path.write_text(
        "# NAS-Bench-301 RS/REA comparison note\n\n"
        "- Benchmark: NAS-Bench-301 CIFAR-10, official xgb_v1.0 surrogate.\n"
        "- Runtime checked with XGBoost 1.7.6; the local ConfigSpace is 1.2.0.\n"
        "- FLOPs and encoding use the existing NAS-Bench-301 evaluator/spec; eight layers, 32 initial channels, 32x32 input, 1 MAC = 1 FLOP, reported in MFLOPs.\n"
        "- Budget: 1,000 distinct exact encodings per seed, seeds 0-29, wrapper mode `encoding`; cache on, repair off.\n"
        "- RS samples 1,000 distinct encodings with the existing NB301 initial-population sampler.\n"
        "- REA: population 40, tournament 10, mutation probability 1/8, 0.5/0.5 online-scaled objective fitness, oldest-member removal.\n"
        "- Mutation uses the existing NB301 node-block operator. The implementation is not random-reset of one gene; no new operator was written.\n"
        "- HV is computed from each run's own evaluated archive, using reference (0.10, 250 MFLOPs) and dividing by the reference-rectangle area. No exact-front fraction or pooled reference is used.\n"
        "- Existing NSGA-II run files were read only. Their per-seed runtime was not recorded, so `runtime_seconds` is blank for NSGA-II.\n"
        f"- NSGA-II sanity gate: mean HV@1000={nsga_mean:.10f}, sample SD={nsga_sd:.10f}; passed the required rounded check 0.2882 +/- 0.0055.\n"
        "- Statistical tests are two-sided paired Wilcoxon tests on seed-matched HV@1000, zero differences dropped, Holm corrected across the two baseline comparisons.\n",
        encoding="utf-8", errors="strict")
    return {"per_seed": per_seed, "summary": summary, "tests": tests,
            "front_rows": len(fronts), "hv_reference": HV_REFERENCE_POINT}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "results/nasbench301/raw")
    args = parser.parse_args(argv)
    result = analyze(args.raw_root)
    print("Summary:")
    for row in result["summary"]:
        print(row)
    print("Paired tests:")
    for row in result["tests"]:
        print(row)
    print(f"Saved {result['front_rows']} final-front rows; reference={result['hv_reference']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
