"""Add the completed NAS-Bench-301 MOEA/D runs to the existing comparison."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.nasbench301.analyze_results import (  # noqa: E402
    HV_REFERENCE_POINT, hypervolume_fraction, pareto,
)
from src.analysis.paired_stats import holm_correct  # noqa: E402

PROCESSED = ROOT / "results/nasbench301/processed"
SEEDS = tuple(range(30))
METHODS = ("NSGA-II", "RS", "REA", "MOEA/D")


def _load_moead(raw_root: Path):
    runs = {}
    runtime = {}
    for seed in SEEDS:
        log = raw_root / "moead" / f"seed_{seed:02d}.jsonl"
        sidecar = log.with_name(f"{log.stem}.evals.jsonl")
        if not log.is_file() or not sidecar.is_file():
            raise FileNotFoundError(f"missing completed MOEA/D artifacts for seed {seed}")
        log_rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        final = next((row for row in reversed(log_rows) if row.get("record_type") == "final"), None)
        if final is None or final.get("seed") != seed or final.get("stopped_by") != "max_unique":
            raise ValueError(f"MOEA/D seed {seed} has no final max_unique record")
        rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()]
        encodings = [tuple(row["encoding"]) for row in rows]
        archive = final.get("archive")
        if (len(rows) != 1000 or len(set(encodings)) != 1000 or archive is None
                or final.get("achieved_unique") != 1000 or final.get("n_calls") != 1000
                or archive.get("unique_evaluations") != 1000
                or archive.get("benchmark_calls") != 1000
                or archive.get("raw_proposals") != archive.get("unique_evaluations") + archive.get("repeated_proposals")
                or archive.get("refused_at_budget") != 0 or archive.get("raw_cap_hit")):
            raise ValueError(f"MOEA/D seed {seed} violates completion/accounting checks: {archive}")
        runs[seed] = rows
        runtime[seed] = float(final["runtime_seconds"])
    return runs, runtime


def _hv(records: list[dict], n: int) -> float:
    points = [(float(row["f1"]), float(row["f2"])) for row in records[:n]]
    if len(points) != n:
        raise ValueError(f"checkpoint {n} has {len(points)} records, expected {n}")
    re, rf = HV_REFERENCE_POINT
    return hypervolume_fraction([(e, f) for e, f in points if e < re and f < rf])


def analyze(raw_root: Path = ROOT / "results/nasbench301/raw") -> dict:
    base_rows = list(csv.DictReader((PROCESSED / "baseline_comparison_per_seed.csv").open(encoding="utf-8")))
    if len(base_rows) != 90:
        raise ValueError(f"existing RS/REA comparison has {len(base_rows)} rows, expected 90")
    moead, runtime = _load_moead(raw_root)
    rows = list(base_rows)
    values: dict[str, dict[int, float]] = {
        method: {int(row["seed"]): float(row["hv_1000"])
                 for row in base_rows if row["method"] == method}
        for method in METHODS[:3]
    }
    front_rows = list(csv.DictReader((PROCESSED / "baseline_comparison_final_fronts.csv").open(encoding="utf-8")))
    for seed in SEEDS:
        records = moead[seed]
        front = pareto([(float(row["f1"]), float(row["f2"])) for row in records])
        front_set = set(front)
        values.setdefault("MOEA/D", {})[seed] = _hv(records, 1000)
        rows.append({
            "method": "MOEA/D", "seed": seed,
            "hv_100": _hv(records, 100), "hv_500": _hv(records, 500),
            "hv_1000": values["MOEA/D"][seed], "final_front_size": len(front),
            "unique_evaluations": len(records), "runtime_seconds": runtime[seed],
        })
        for evaluation, record in enumerate(records, 1):
            point = (float(record["f1"]), float(record["f2"]))
            if point in front_set:
                front_rows.append({
                    "method": "MOEA/D", "seed": seed, "evaluation": evaluation,
                    "validation_error": point[0], "flops_millions": point[1],
                    "encoding": json.dumps(record["encoding"], separators=(",", ":")),
                })

    summaries = []
    for method in METHODS:
        arr = np.asarray([values[method][seed] for seed in SEEDS], dtype=float)
        mean, sd = float(arr.mean()), float(arr.std(ddof=1))
        summaries.append({"method": method, "n_seeds": 30, "mean_hv_1000": mean,
                          "sample_sd_hv_1000": sd, "mean_plus_minus_sd": f"{mean:.10f} +/- {sd:.10f}"})

    tests, pvalues = [], []
    for baseline in METHODS[1:]:
        nsga = np.asarray([values["NSGA-II"][seed] for seed in SEEDS])
        other = np.asarray([values[baseline][seed] for seed in SEEDS])
        diff = nsga - other
        test = wilcoxon(nsga, other, alternative="two-sided", zero_method="wilcox")
        pvalues.append(float(test.pvalue))
        tests.append({"comparison": f"NSGA-II vs {baseline}", "n_pairs": 30,
                      "wilcoxon_W": float(test.statistic), "p_raw": float(test.pvalue),
                      "nsga2_wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                      "nsga2_losses": int((diff < 0).sum())})
    for row, adjusted in zip(tests, holm_correct(pvalues)):
        row["p_holm"] = float(adjusted)

    outputs = {
        "baseline_comparison_with_moead_per_seed.csv": (rows,
            ["method", "seed", "hv_100", "hv_500", "hv_1000", "final_front_size",
             "unique_evaluations", "runtime_seconds"]),
        "baseline_comparison_with_moead_summary.csv": (summaries,
            ["method", "n_seeds", "mean_hv_1000", "sample_sd_hv_1000", "mean_plus_minus_sd"]),
        "baseline_comparison_with_moead_paired_tests.csv": (tests,
            ["comparison", "n_pairs", "wilcoxon_W", "p_raw", "p_holm",
             "nsga2_wins", "ties", "nsga2_losses"]),
        "baseline_comparison_with_moead_final_fronts.csv": (front_rows,
            ["method", "seed", "evaluation", "validation_error", "flops_millions", "encoding"]),
    }
    collisions = [str(PROCESSED / name) for name in outputs if (PROCESSED / name).exists()]
    if collisions:
        raise FileExistsError("refusing to overwrite MOEA/D analysis outputs: " + ", ".join(collisions))
    for name, (data, fields) in outputs.items():
        with (PROCESSED / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)
    note = (
        "# NAS-Bench-301 comparison including MOEA/D\n\n"
        "Benchmark: NAS-Bench-301 CIFAR-10 with official xgb_v1.0 surrogate (XGBoost 1.7.6). "
        "All methods use the existing adapter and evaluator, exact-encoding cache wrapper, and "
        "FLOPs counter (eight layers, 32 initial channels, 32x32 input, 1 MAC = 1 FLOP).\n\n"
        "MOEA/D uses 40 evenly spaced weight vectors, neighborhood size 5, online-scaled "
        "Tchebycheff scalarization, crossover probability 0.9, and the existing NB301 node-block "
        "mutation operator with pm=1/8. Repair is off. Budget is 1,000 unique encodings per run, "
        "seeds 0-29, with a 10,000 raw-proposal safeguard. No settings were tuned.\n\n"
        "HV uses each run's own evaluated archive and reference (0.10, 250 MFLOPs), normalized by "
        "the reference rectangle. Out-of-reference points contribute zero. No exact-front fraction "
        "or pooled best-known front is used. The extended Wilcoxon tests are paired by seed and "
        "Holm-corrected across three baseline comparisons.\n\n"
        "Run command: `.venv-nb301\\Scripts\\python.exe experiments\\nasbench301\\run_moead.py --resume`.\n"
    )
    note_path = PROCESSED / "baseline_comparison_with_moead_note.md"
    if note_path.exists():
        raise FileExistsError(note_path)
    note_path.write_text(note, encoding="utf-8")
    return {"summaries": summaries, "tests": tests, "front_rows": len(front_rows)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "results/nasbench301/raw")
    args = parser.parse_args(argv)
    result = analyze(args.raw_root)
    for row in result["summaries"]:
        print(row)
    for row in result["tests"]:
        print(row)
    print(f"Saved {result['front_rows']} final-front rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
