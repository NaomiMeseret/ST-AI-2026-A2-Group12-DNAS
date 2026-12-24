"""Validate and summarize completed qNEHVI runs; optionally compare NSGA-II."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import math
import numpy as np


def _load_rows(path, *, qnehvi):
    data = json.loads(Path(path).read_text())
    if data.get("status") != "complete":
        raise ValueError(f"incomplete result: {path}")
    if qnehvi:
        rows = data.get("records", [])
        keys = [row["key"] for row in rows]
    else:
        rows = data.get("evaluations", [])
        keys = [row.get("canonical_hash", row.get("key")) for row in rows]
    if len(rows) != len(keys) or any(key is None for key in keys) or len(set(keys)) != len(keys):
        raise ValueError(f"missing or duplicate architecture identities in {path}")
    objectives = np.asarray([[row["f1"], row["f2"]] for row in rows], dtype=float)
    if objectives.ndim != 2 or objectives.shape[1] != 2 or not np.isfinite(objectives).all():
        raise ValueError(f"invalid objective records in {path}")
    return data, rows, objectives


def _stats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0}
    return {"n": int(len(values)), "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "median": float(np.median(values)), "q1": float(np.quantile(values, .25)),
            "q3": float(np.quantile(values, .75)), "iqr": float(np.quantile(values, .75) - np.quantile(values, .25))}


def _write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _svg_lines(path, xs, series, title, y_label):
    """Write a small dependency-free SVG line chart from series of (name, values)."""
    width, height = 900, 520
    left, right, top, bottom = 82, 28, 50, 76
    x_min, x_max = float(min(xs)), float(max(xs))
    all_y = [float(v) for _, vals in series for v in vals if np.isfinite(v)]
    y_min, y_max = (min(all_y), max(all_y)) if all_y else (0.0, 1.0)
    if math.isclose(y_min, y_max):
        y_max = y_min + 1.0
    pad = .05 * (y_max - y_min)
    y_min -= pad
    y_max += pad
    colors = ["#1769aa", "#d1495b", "#2a9d8f", "#6a4c93"]
    sx = lambda x: left + (float(x) - x_min) / (x_max - x_min or 1) * (width - left - right)
    sy = lambda y: top + (y_max - float(y)) / (y_max - y_min) * (height - top - bottom)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="18" font-weight="bold">{title}</text>']
    for i in range(6):
        value = y_min + (y_max - y_min) * i / 5
        yy = sy(value)
        out.append(f'<line x1="{left}" y1="{yy:.2f}" x2="{width-right}" y2="{yy:.2f}" stroke="#e4e7eb"/>')
        out.append(f'<text x="{left-10}" y="{yy+4:.2f}" text-anchor="end" font-family="Arial" font-size="11">{value:.3f}</text>')
    out += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
            f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
            f'<text x="{width/2}" y="{height-25}" text-anchor="middle" font-family="Arial" font-size="13">Unique evaluations</text>',
            f'<text transform="translate(20 {height/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="13">{y_label}</text>']
    for idx, (name, vals) in enumerate(series):
        color = colors[idx % len(colors)]
        coords = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(xs, vals) if np.isfinite(y))
        out.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        lx, ly = width - right - 185, top + 18 + idx * 22
        out.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+24}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        out.append(f'<text x="{lx+32}" y="{ly+4}" font-family="Arial" font-size="12">{name}</text>')
    out.append('</svg>')
    Path(path).write_text("\n".join(out), encoding="utf-8")


def _svg_boxplot(path, grouped, title, y_label):
    width, height = 700, 520
    left, right, top, bottom = 82, 35, 50, 78
    all_values = [float(x) for values in grouped.values() for x in values]
    y_min, y_max = min(all_values), max(all_values)
    if math.isclose(y_min, y_max): y_max = y_min + 1
    pad = .06 * (y_max-y_min); y_min -= pad; y_max += pad
    sy = lambda y: top + (y_max-float(y))/(y_max-y_min)*(height-top-bottom)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="18" font-weight="bold">{title}</text>']
    for i in range(6):
        y = y_min + (y_max-y_min)*i/5; yy=sy(y)
        out.append(f'<line x1="{left}" y1="{yy:.2f}" x2="{width-right}" y2="{yy:.2f}" stroke="#e4e7eb"/>')
        out.append(f'<text x="{left-10}" y="{yy+4:.2f}" text-anchor="end" font-family="Arial" font-size="11">{y:.3f}</text>')
    colors = ["#1769aa", "#d1495b"]
    names = list(grouped)
    for i, name in enumerate(names):
        vals = np.asarray(grouped[name], dtype=float)
        q1, med, q3 = np.quantile(vals, [.25, .5, .75]); lo, hi = vals.min(), vals.max()
        x = left + (i+1)*(width-left-right)/(len(names)+1); color=colors[i % len(colors)]
        out.append(f'<line x1="{x:.1f}" y1="{sy(lo):.2f}" x2="{x:.1f}" y2="{sy(hi):.2f}" stroke="{color}" stroke-width="2"/>')
        out.append(f'<rect x="{x-45:.1f}" y="{sy(q3):.2f}" width="90" height="{sy(q1)-sy(q3):.2f}" fill="{color}" fill-opacity=".18" stroke="{color}" stroke-width="2"/>')
        out.append(f'<line x1="{x-45:.1f}" y1="{sy(med):.2f}" x2="{x+45:.1f}" y2="{sy(med):.2f}" stroke="{color}" stroke-width="3"/>')
        out.append(f'<text x="{x:.1f}" y="{height-bottom+25}" text-anchor="middle" font-family="Arial" font-size="13">{name}</text>')
    out += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
            f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
            f'<text transform="translate(20 {height/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="13">{y_label}</text>', '</svg>']
    Path(path).write_text("\n".join(out), encoding="utf-8")


def process(root, output, exact_front_path=None, baseline_root=None):
    """Write validated per-seed metrics, aggregates, optional paired comparison, and SVGs."""
    from analysis.metrics import hv_fraction, non_dominated

    root, output = Path(root), Path(output)
    exact = ranges = None
    if exact_front_path:
        artifact = json.loads(Path(exact_front_path).read_text())
        exact = artifact["exact_front"]
        ranges = artifact.get("normalization_bounds")
        if ranges is None:
            ranges = artifact["normalization"]["bounds"]
    q_runs, baseline_runs = {}, {}
    q_rows = []
    pareto_rows = []
    for path in sorted(root.glob("seed_*/result.json")):
        data, rows, f = _load_rows(path, qnehvi=True)
        seed = int(data["seed"])
        if len(f) != int(data.get("counters", {}).get("n_unique", -1)):
            raise ValueError(f"seed {seed} unique counter does not match record count")
        row = {"seed": seed, "n_unique": len(f), "n_calls": data["counters"]["n_calls"],
               "n_duplicates": data["counters"]["n_duplicates"], "n_invalid": data["counters"]["n_invalid"],
               "pareto_size": len(data.get("pareto_front", [])),
               "front_objective_vectors": len(non_dominated(f)),
               "best_validation_error": float(f[:, 0].min()), "best_flops": float(f[:, 1].min()),
               "total_seconds": float(data["runtime"]["total_seconds"]),
               "surrogate_fit_seconds": float(data["runtime"]["surrogate_fit_seconds"]),
               "acquisition_selection_seconds": float(data["runtime"]["acquisition_selection_seconds"])}
        for field in ("n_cache_hits", "n_proposals", "n_model_fits", "n_acquisition_evaluations"):
            row[field] = data["counters"].get(field)
        for field in ("benchmark_evaluation_seconds", "candidate_generation_seconds"):
            row[field] = data["runtime"].get(field)
        if exact is not None:
            row["hv_fraction"] = float(hv_fraction(f, exact, ranges))
            row["igd"] = float(__import__("analysis.metrics", fromlist=["igd"]).igd(f, exact, ranges))
        q_rows.append(row); q_runs[seed] = (data, rows, f)
        for record in data.get("pareto_front", []):
            pareto_rows.append({"seed": seed, **{k: record.get(k) for k in ("key", "f1", "f2", "architecture")}})

    if not q_rows:
        raise ValueError(f"no completed qNEHVI results found under {root}")
    expected_seeds = sorted(q_runs)
    if baseline_root:
        base_root = Path(baseline_root) / "raw" if (Path(baseline_root) / "raw").is_dir() else Path(baseline_root)
        for seed in expected_seeds:
            path = base_root / f"seed_{seed:02d}.json"
            if not path.is_file():
                raise FileNotFoundError(f"missing matched baseline seed {seed}: {path}")
            data, rows, f = _load_rows(path, qnehvi=False)
            if int(data["seed"]) != seed or len(f) != 1000:
                raise ValueError(f"baseline seed {seed} does not contain exactly 1,000 evaluations")
            baseline_runs[seed] = (data, rows, f)
    for row in q_rows:
        if baseline_runs:
            seed = row["seed"]; bf = baseline_runs[seed][2]
            if len(q_runs[seed][2]) != 1000:
                raise ValueError(f"qNEHVI seed {seed} does not contain exactly 1,000 unique evaluations")
            row["baseline_n_unique"] = len(bf)
            row["baseline_best_validation_error"] = float(bf[:, 0].min())
            row["baseline_best_flops"] = float(bf[:, 1].min())
            row["baseline_front_objective_vectors"] = len(non_dominated(bf))
            row["baseline_total_seconds"] = baseline_runs[seed][0].get("runtime_seconds")
            if exact is not None:
                row["baseline_hv_fraction"] = float(hv_fraction(bf, exact, ranges))

    output.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(output.with_name("per_seed_metrics.csv"), q_rows, list(q_rows[0]))
    aggregate = {}
    metrics = [key for key in q_rows[0] if key not in {"seed"} and all(isinstance(row.get(key), (int, float)) for row in q_rows)]
    aggregate_rows = []
    for key in metrics:
        aggregate[key] = _stats([row[key] for row in q_rows])
        aggregate_rows.append({"metric": key, **aggregate[key]})
    report = {"benchmark": q_runs[expected_seeds[0]][0].get("benchmark"),
              "dataset": q_runs[expected_seeds[0]][0].get("dataset"), "runs": q_rows,
              "source_run": str(root), "source_manifest": str(root / "manifest.json") if (root / "manifest.json").is_file() else None,
              "n_completed": len(q_rows), "aggregate": aggregate,
              "exact_front_path": str(exact_front_path) if exact_front_path else None,
              "baseline_root": str(baseline_root) if baseline_root else None}
    _write_csv(output.with_name("aggregate_metrics.csv"), aggregate_rows, ["metric", "n", "mean", "std", "median", "q1", "q3", "iqr"])
    _write_csv(output.with_name("pareto_solutions.csv"), pareto_rows, ["seed", "key", "f1", "f2", "architecture"])

    comparison = None
    if baseline_runs and exact is not None:
        from scipy.stats import wilcoxon
        q_hv = np.asarray([q_rows[i]["hv_fraction"] for i in range(len(q_rows))], dtype=float)
        b_hv = np.asarray([q_rows[i]["baseline_hv_fraction"] for i in range(len(q_rows))], dtype=float)
        differences = q_hv - b_hv
        if np.any(differences != 0):
            test = wilcoxon(q_hv, b_hv, zero_method="wilcox", alternative="two-sided")
            pvalue = float(test.pvalue)
        else:
            pvalue = 1.0
        comparison = {"metric": "final_hv_fraction", "n_pairs": len(differences),
                      "qnehvi": _stats(q_hv), "nsga2": _stats(b_hv),
                      "paired_difference_qnehvi_minus_nsga2": _stats(differences),
                      "wilcoxon_signed_rank_p_two_sided": pvalue}
        comparison["other_paired_differences_qnehvi_minus_nsga2"] = {
            metric: _stats([row[metric] - row[f"baseline_{metric}"] for row in q_rows])
            for metric in ("best_validation_error", "best_flops", "front_objective_vectors")
        }
        report["paired_comparison"] = comparison
        output.with_name("paired_comparison.json").write_text(json.dumps(comparison, indent=2))

        checkpoints = list(range(60, 1001, 20))
        q_means, b_means = [], []
        for checkpoint in checkpoints:
            q_vals, b_vals = [], []
            for seed in expected_seeds:
                qf = q_runs[seed][2][:checkpoint]
                bf = baseline_runs[seed][2][:checkpoint]
                q_vals.append(float(hv_fraction(qf, exact, ranges)))
                b_vals.append(float(hv_fraction(bf, exact, ranges)))
            q_means.append(float(np.mean(q_vals))); b_means.append(float(np.mean(b_vals)))
        figures = output.parent / "figures"; figures.mkdir(parents=True, exist_ok=True)
        _svg_lines(figures / "hv_fraction_convergence.svg", checkpoints,
                   [("qNEHVI", q_means), ("NSGA-II", b_means)], "NAS-Bench-101 hypervolume convergence", "Hypervolume fraction")
        _svg_boxplot(figures / "hv_fraction_boxplot.svg", {"qNEHVI": q_hv, "NSGA-II": b_hv},
                     "NAS-Bench-101 final hypervolume fraction", "Hypervolume fraction")
        report["figures"] = [str(figures / "hv_fraction_convergence.svg"), str(figures / "hv_fraction_boxplot.svg")]

    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exact-front", type=Path, help="Exact-front JSON for normalized HV/IGD")
    p.add_argument("--baseline-root", type=Path, help="Matched NSGA-II run root (containing raw/)")
    a = p.parse_args()
    print(json.dumps(process(a.root, a.output, a.exact_front, a.baseline_root), indent=2))


if __name__ == "__main__":
    main()
