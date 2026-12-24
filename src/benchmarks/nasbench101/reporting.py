"""Rebuild research outputs from saved runs without opening a benchmark."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    a = np.asarray(values, dtype=float)
    return dict(zip(("mean", "std", "median", "min", "max", "q1", "q3"),
                    map(float, (a.mean(), a.std(ddof=1) if len(a) > 1 else 0,
                                np.median(a), a.min(), a.max(),
                                np.quantile(a, .25), np.quantile(a, .75)))))


def build_report(run_dir, reference=None):
    root = Path(run_dir)
    raw = sorted((root / "raw").glob("seed_*.json"))
    if not raw:
        raise ValueError("No raw seed files found")
    for name in ("processed", "tables", "figures", "report"):
        (root / name).mkdir(exist_ok=True)
    runs = [json.loads(p.read_text()) for p in raw]
    summary, history, details, repeats, fronts, trajectory = [], [], [], [], [], []
    for run in runs:
        seed = run["seed"]
        records = run.get("evaluations", [])
        points = np.array([[r["f1"], r["f2"]] for r in records], dtype=float).reshape(-1, 2)
        from analysis.metrics import non_dominated, hv_fraction
        front = non_dominated(points) if len(points) else points
        def hv(p):
            if reference is None or not len(p):
                return "NR"
            return float(hv_fraction(p, reference["exact_front"], reference["normalization_bounds"]))
        for i, r in enumerate(records):
            base = {"seed": seed, "evaluation": i + 1, "canonical_hash": r["canonical_hash"],
                    "f1": r["f1"], "f2": r["f2"]}
            history.append(base)
            details.append({**base, "graph": json.dumps(r["graph"], separators=(",", ":"))})
            repeats.append({**base, "n_trials": r["metadata"]["n_trials"],
                            "mean_validation_accuracy": r["metadata"]["mean_validation_accuracy"],
                            "validation_accuracies": json.dumps(r["metadata"]["validation_accuracies"])})
            if any(np.array_equal(points[i], f) for f in front):
                fronts.append({**base, "graph": json.dumps(r["graph"], separators=(",", ":"))})
            trajectory.append({**base, "hv_fraction": hv(points[:i+1]) if reference else "NR"})
        summary.append({
            "seed": seed, "status": run["status"], "stopped_by": run.get("stopped_by", "NR"),
            "unique": len(records), "proposals": run.get("total_proposals", "NR"),
            "runtime_seconds": run["runtime_seconds"], "front_vectors": len(front),
            "hv_fraction": hv(front), "best_f1": float(points[:, 0].min()) if len(points) else "NR",
            "best_f2": float(points[:, 1].min()) if len(points) else "NR",
            "evaluations_per_proposal": len(records) / run["total_proposals"]
            if run.get("total_proposals", 0) else "NR",
            "error": run.get("error", ""),
        })
    basefields = ["seed", "evaluation", "canonical_hash", "f1", "f2"]
    fields = list(summary[0])
    write_csv(root / "processed/all_runs_summary.csv", summary, fields)
    write_csv(root / "processed/per_seed_metrics.csv", summary, fields)
    write_csv(root / "processed/evaluation_history.csv", history, basefields)
    write_csv(root / "processed/architecture_details.csv", details, basefields + ["graph"])
    write_csv(root / "processed/pareto_solutions.csv", fronts, basefields + ["graph"])
    write_csv(root / "processed/validation_repeat_summary.csv", repeats, basefields +
              ["n_trials", "mean_validation_accuracy", "validation_accuracies"])
    write_csv(root / "processed/runtime_summary.csv", summary, fields)
    write_csv(root / "processed/convergence.csv", trajectory, basefields + ["hv_fraction"])
    aggregate = []
    for field in ("unique", "proposals", "runtime_seconds", "front_vectors", "hv_fraction",
                  "best_f1", "best_f2", "evaluations_per_proposal"):
        values = [r[field] for r in summary if isinstance(r[field], (int, float))]
        aggregate.append({"metric": field, "n": len(values),
                          **(describe(values) if values else {})})
    write_csv(root / "processed/aggregate_metrics.csv", aggregate,
              ["metric", "n", "mean", "std", "median", "min", "max", "q1", "q3"])
    for filename, rows, cols in (
        ("per_seed_results.csv", summary, fields),
        ("aggregate_performance.csv", aggregate, ["metric", "n", "mean", "std", "median", "min", "max", "q1", "q3"]),
        ("pareto_solutions.csv", fronts, basefields + ["graph"]),
    ):
        write_csv(root / "tables" / filename, rows, cols)
    if history:
        from .plots import line_plot, variability_plot
        def series(rows, x, y, cumulative=False):
            result = []
            for run in runs:
                selected = [r for r in rows if r["seed"] == run["seed"]]
                if selected:
                    values = [r[y] for r in selected]
                    if cumulative:
                        values = np.minimum.accumulate(values).tolist()
                    result.append([(r[x], v) for r, v in zip(selected, values)])
            return result
        line_plot(root / "figures/pareto.svg", series(fronts, "f1", "f2"),
                  "Validation error", "Network FLOPs", points_only=True)
        line_plot(root / "figures/validation_convergence.svg",
                  series(history, "evaluation", "f1", True), "Evaluation", "Best validation error")
        line_plot(root / "figures/flops_convergence.svg",
                  series(history, "evaluation", "f2", True), "Evaluation", "Best network FLOPs")
        variability_plot(root / "figures/runtime.svg", [r["runtime_seconds"] for r in summary],
                         "Runtime (seconds)")
        variability_plot(root / "figures/validation_variability.svg",
                         [r["best_f1"] for r in summary if r["best_f1"] != "NR"],
                         "Best validation error")
        if reference:
            line_plot(root / "figures/hypervolume.svg", series(trajectory, "evaluation", "hv_fraction"),
                      "Evaluation", "Hypervolume fraction")
    text = ["# NAS-Bench-101 experimental report", "",
            f"Recorded runs: {len(runs)}. Successful runs: {sum(r['status'] == 'complete' for r in runs)}.",
            "Dataset: CIFAR-10, 108 epochs. Objectives: mean validation error and calculated network FLOPs.",
            "Validation repeats and architecture details are preserved in the processed CSV files.",
            "FLOPs count two operations per MAC, plus pooling comparisons and global averaging. "
            "Batch normalization, activation, additions and concatenation are excluded.",
            "## Results", "",
            "See tables/per_seed_results.csv and tables/aggregate_performance.csv for seed results and variability.",
            "Pareto solutions and evaluation histories are in processed/. Figures are in figures/.",
            "Hypervolume uses the supplied reference front and bounds." if reference else
            "Hypervolume is NR because no reference front and normalization bounds were supplied.",
            "No significance test is performed for a single method. Failed runs remain in the summary.",
            "The experiment configuration and environment are in experiment_metadata.json."]
    (root / "report/NASBench101_Experimental_Report.md").write_text("\n".join(text) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text()) if args.reference else None
    build_report(args.run_dir, reference)


if __name__ == "__main__":
    main()
