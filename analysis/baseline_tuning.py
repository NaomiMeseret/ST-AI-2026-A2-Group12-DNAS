"""Summarize approved Phase 3 REA/MOEA-D CIFAR-10 tuning runs.

Scores each completed seed's evaluation sidecar against the saved exact front.
No benchmark is initialized by this analysis module.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analysis.metrics import hv_fraction, igd, load_exact

TUNING_SEEDS = tuple(range(100, 105))
HV_TIE_TOLERANCE = 0.001
REA_GRID = tuple({"tournament": t, "run_label": f"tournament_{t}"} for t in (5, 10, 20))
MOEAD_GRID = tuple({"neighbourhood": n, "pc": pc,
                    "run_label": f"neighbourhood_{n}_pc_{str(pc).replace('.', '_')}"}
                   for n in (5, 10) for pc in (0.8, 0.9))


def configurations():
    return {"rea": list(REA_GRID), "moead": list(MOEAD_GRID)}


def _select_configuration(method, config_summaries):
    complete = [s for s in config_summaries if s["status"] == "complete"]
    if not complete:
        return {"method": method, "status": "no complete configuration",
                "missing_configs": [s["run_label"] for s in config_summaries]}
    best_hv = max(s["median_hv"] for s in complete)
    tied = [s for s in complete
            if (best_hv - s["median_hv"] <= HV_TIE_TOLERANCE
                or np.isclose(best_hv - s["median_hv"], HV_TIE_TOLERANCE,
                              rtol=0, atol=1e-12))]
    best_igd = min(s["median_igd"] for s in tied)
    tied = [s for s in tied if s["median_igd"] == best_igd]
    if method == "rea":
        winner = min(tied, key=lambda s: (s["tournament"], s["run_label"]))
    else:
        winner = min(tied, key=lambda s: (s["neighbourhood"], s["pc"], s["run_label"]))
    return {**winner, "selection_rule":
        f"max median HV; configurations within {HV_TIE_TOLERANCE} absolute HV then min median IGD; "
        "remaining tie resolved by simpler settings"}


def _records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def analyze(results_root, exact_path, *, seeds=TUNING_SEEDS, budget=1000):
    artifact = json.loads(Path(exact_path).read_text(encoding="utf-8"))
    if artifact.get("dataset") != "cifar10-valid" or int(artifact.get("n_encodings", -1)) != 15625:
        raise ValueError("tuning requires the NAS-Bench-201 CIFAR-10 exact front over 15,625 encodings")
    exact, ranges = load_exact(exact_path)
    rows, summaries, selected = [], [], {}
    for method, configs in configurations().items():
        config_summaries = []
        for cfg in configs:
            config_rows = []
            missing = []
            runtime_values = []
            for seed in seeds:
                base = Path(results_root) / "nasbench201" / "cifar10" / method / cfg["run_label"]
                log_path = base / f"budget_{budget}" / f"seed_{seed:02d}.jsonl"
                sidecar_path = base / f"budget_{budget}" / f"seed_{seed:02d}.evals.jsonl"
                if not log_path.is_file() or not sidecar_path.is_file():
                    missing.append(seed)
                    rows.append({"method": method, **cfg, "seed": seed, "budget": budget,
                                 "status": "missing", "hv_fraction": None, "igd": None,
                                 "runtime_seconds": None})
                    continue
                records = _records(log_path)
                header = next((r for r in records if "config" in r and "seed" in r), None)
                final = next((r for r in reversed(records) if "achieved_unique" in r), None)
                runtime_record = next((r for r in reversed(records)
                                       if "runner_runtime_seconds" in r), None)
                evaluations = _records(sidecar_path)
                runtime = (runtime_record or {}).get("runner_runtime_seconds")
                if runtime is not None:
                    runtime = float(runtime)
                    if np.isfinite(runtime):
                        runtime_values.append(runtime)
                    else:
                        runtime = None
                config_record = {} if header is None else header["config"]
                archive_record = {} if final is None else final.get("archive", {})
                params_match = all(config_record.get(k) == v for k, v in cfg.items()
                                   if k != "run_label")
                reached = (final is not None and final.get("stopped_by") == "max_unique"
                           and int(final.get("achieved_unique", -1)) == budget
                           and int(archive_record.get("unique_evaluations", -1)) == budget
                           and header is not None and int(header.get("seed", -1)) == seed
                           and int(config_record.get("max_unique", -1)) == budget
                           and int(config_record.get("mu", -1)) == 40
                           and config_record.get("budget_unit") == "canonical_class"
                           and params_match
                           and len(evaluations) == budget
                           and len({r.get("index") for r in evaluations}) == budget)
                if not reached:
                    missing.append(seed)
                    rows.append({"method": method, **cfg, "seed": seed, "budget": budget,
                                 "status": "incomplete", "hv_fraction": None, "igd": None,
                                 "runtime_seconds": runtime})
                    continue
                points = np.asarray([[r["f1"], r["f2"]] for r in evaluations[:budget]], dtype=float)
                if points.shape != (budget, 2) or not np.isfinite(points).all():
                    raise ValueError(f"invalid evaluation sidecar: {sidecar_path}")
                row = {"method": method, **cfg, "seed": seed, "budget": budget,
                       "status": "complete", "hv_fraction": hv_fraction(points, exact, ranges),
                       "igd": igd(points, exact, ranges),
                       "runtime_seconds": runtime}
                rows.append(row)
                config_rows.append(row)
            complete = len(config_rows) == len(seeds)
            summary = {"method": method, **cfg, "budget": budget,
                       "expected_seeds": list(seeds), "completed_seeds": [r["seed"] for r in config_rows],
                       "missing_seeds": sorted(set(missing)), "status": "complete" if complete else "incomplete",
                       "metric_seed_count": len(config_rows),
                       "median_hv": float(np.median([r["hv_fraction"] for r in config_rows]))
                       if config_rows else None,
                       "median_igd": float(np.median([r["igd"] for r in config_rows]))
                       if config_rows else None,
                       "runtime_seed_count": len(runtime_values),
                       "median_runtime_seconds": float(np.median(runtime_values))
                       if runtime_values else None}
            summaries.append(summary)
            config_summaries.append(summary)
        selected[method] = _select_configuration(method, config_summaries)
    return rows, summaries, selected


def write_results(rows, summaries, selected, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = [out / "tuning_summary.csv", out / "tuning_summary.json",
               out / "selected_configurations.json"]
    existing = [p for p in targets if p.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite tuning analysis: {existing}")
    fields = ["record_type", "method", "run_label", "tournament", "neighbourhood", "pc",
              "seed", "budget", "status", "hv_fraction", "igd", "runtime_seconds",
              "median_hv", "median_igd", "median_runtime_seconds", "metric_seed_count",
              "runtime_seed_count", "completed_seeds", "missing_seeds"]
    with targets[0].open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({"record_type": "seed", **row})
        for summary in summaries:
            writer.writerow({**summary,
                             "record_type": "configuration_summary",
                             "completed_seeds": ";".join(map(str, summary["completed_seeds"])),
                             "missing_seeds": ";".join(map(str, summary["missing_seeds"]))})
    targets[1].write_text(json.dumps({"per_seed": rows, "configurations": summaries}, indent=2) + "\n",
                          encoding="utf-8", errors="strict")
    targets[2].write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8", errors="strict")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results/sweeps/phase3_rea_moead/tuning"))
    parser.add_argument("--exact-front", type=Path, default=Path("results/processed/exact/cifar10.json"))
    parser.add_argument("--out", type=Path, default=Path("results/sweeps/phase3_rea_moead/tuning_analysis"))
    args = parser.parse_args(argv)
    results = analyze(args.results_root, args.exact_front)
    write_results(*results, args.out)
    print(f"wrote {args.out / 'tuning_summary.csv'}")
    print(f"wrote {args.out / 'tuning_summary.json'}")
    print(f"wrote {args.out / 'selected_configurations.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
