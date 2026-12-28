"""Score saved NAS-Bench-101 runs and compare matched complete seeds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analysis.metrics import hv_fraction, igd, non_dominated
from experiments.nasbench101.run_baselines import DEFAULT_REFERENCE, load_reference
from src.analysis.paired_stats import holm_correct, paired_effects, paired_wilcoxon


def score_run(run, reference, budget):
    """Return None for incomplete runs; never score an underspent budget."""
    rows = run.get("evaluations", [])
    if run.get("status") != "complete" or len(rows) != budget or run.get("stopped_by") != "max_unique":
        return None
    keys = [r["canonical_hash"] for r in rows]
    if len(set(keys)) != budget:
        raise ValueError("Duplicate canonical classes in saved evaluations")
    points = np.asarray([[r["f1"], r["f2"]] for r in rows], dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite objectives")
    front = non_dominated(points)
    exact, bounds = reference["exact_front"], reference["normalization_bounds"]
    return {"hv_fraction": hv_fraction(front, exact, bounds), "igd": igd(front, exact, bounds),
            "best_f1": float(points[:, 0].min()), "best_f2": float(points[:, 1].min()),
            "proposals": run.get("total_proposals"), "runtime_seconds": run.get("runtime_seconds")}


def load_run_dir(root, reference, budget):
    root = Path(root)
    metadata_path = root / "experiment_metadata.json"
    if not metadata_path.exists():
        metadata_path = root / "report/experiment_metadata.json"
    meta = json.loads(metadata_path.read_text())
    if (meta.get("benchmark", "").lower().replace("-", "") != "nasbench101"
            or meta.get("dataset") != "cifar10" or meta.get("epochs") != 108
            or meta.get("dataset_checksum") != reference.get("dataset_sha256")):
        raise ValueError(f"Benchmark or dataset checksum mismatch: {metadata_path}")
    config = meta["config"]
    if config["optimization"]["max_unique"] != budget:
        raise ValueError(f"Budget mismatch: {metadata_path}")
    if config["network"] != reference["network"]:
        raise ValueError(f"FLOPs network mismatch: {metadata_path}")
    rows, seen, incomplete = {}, set(), []
    for path in sorted((root / "raw").glob("seed_*.json")):
        run = json.loads(path.read_text())
        seed = run["seed"]
        if seed in seen or seed not in range(30) or path.name != f"seed_{seed:02d}.json":
            raise ValueError(f"Invalid or duplicate seed: {path}")
        seen.add(seed)
        score = score_run(run, reference, budget)
        if score is None:
            incomplete.append(seed)
        else:
            rows[seed] = score
    return meta, rows, sorted(set(incomplete) | (set(range(30)) - seen))


def analyze(run_dirs, reference, budget=1000, focus=None):
    loaded = [load_run_dir(root, reference, budget) for root in run_dirs]
    labels = [meta["algorithm"] if "algorithm" in meta else "NSGA-II-Repair" for meta, _, _ in loaded]
    if len(set(labels)) != len(labels):
        raise ValueError("Supply only one run directory per method")
    if labels[0] != "NSGA-II-Repair":
        raise ValueError("First directory must be the NSGA-II-Repair reference run")
    summaries, comparisons = [], []
    for label, (_, scores, missing) in zip(labels, loaded):
        summary = {"method": label, "completed_seeds": sorted(scores), "incomplete_or_missing": missing}
        for metric in ("hv_fraction", "igd", "best_f1", "best_f2", "proposals", "runtime_seconds"):
            values = [s[metric] for s in scores.values() if s[metric] is not None]
            summary[metric] = {"n": len(values), "mean": float(np.mean(values)) if values else None,
                               "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
        summaries.append(summary)
    if focus is not None and focus not in labels:
        raise ValueError(f"Focus method not supplied: {focus}")
    reference_label = focus or labels[0]
    baseline = loaded[labels.index(reference_label)][1]
    for label, (_, scores, _) in zip(labels, loaded):
        if label == reference_label:
            continue
        seeds = sorted(set(baseline) & set(scores))
        for metric in ("hv_fraction", "igd"):
            row = {"method": label, "comparator": reference_label, "metric": metric, "seeds": seeds, "n_pairs": len(seeds),
                   "p_raw": None, "p_holm": None}
            if seeds:
                a = np.array([baseline[s][metric] for s in seeds])
                b = np.array([scores[s][metric] for s in seeds])
                n, median, effect = paired_effects(a, b)
                _, p = paired_wilcoxon(a, b)
                row.update(n_nonzero=n, median_difference=float(median), mean_difference=float((a-b).mean()),
                           rank_biserial=float(effect), p_raw=p)
            comparisons.append(row)
    tested = [r for r in comparisons if r["p_raw"] is not None]
    for row, p in zip(tested, holm_correct([r["p_raw"] for r in tested])):
        row["p_holm"] = float(p)
    return {"budget": budget, "reference_point": [1.1, 1.1], "difference": f"{reference_label} minus method",
            "holm_family": "all available method-by-metric comparisons in this invocation",
            "sources": [str(p) for p in run_dirs], "summaries": summaries, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="NSGA-II-Repair directory first, then RS/REA")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--focus", help="Method to compare against all others, e.g. MOEA/D")
    parser.add_argument("--output", type=Path, required=True, help="New directory; must not already exist")
    args = parser.parse_args()
    reference = load_reference(args.reference)
    result = analyze(args.run_dirs, reference, focus=args.focus)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.output / "paired_comparisons.csv").open("w", newline="") as stream:
        fields = ["comparator", "method", "metric", "n_pairs", "n_nonzero", "mean_difference", "median_difference", "rank_biserial", "p_raw", "p_holm"]
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["comparisons"])


if __name__ == "__main__":
    main()
