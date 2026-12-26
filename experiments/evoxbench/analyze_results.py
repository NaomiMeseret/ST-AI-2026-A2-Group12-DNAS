"""Summarize EvoXBench runs and write tables, SVG figures, and a report."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COLORS = ("#2563eb", "#0f766e", "#9333ea", "#c2410c", "#be123c", "#4d7c0f")
HV_REFERENCE_POINT = (0.25, 300.0)  # validation-error fraction, MFLOPs


def read_run(path: Path) -> dict:
    result = {"path": path, "header": None, "generations": [], "final": None, "parse_error": ""}
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    result["parse_error"] = f"line {line_number}: {exc}"
                    break
                kind = record.get("record_type")
                if kind == "header":
                    result["header"] = record
                elif kind == "generation":
                    result["generations"].append(record)
                elif kind == "final":
                    result["final"] = record
    except OSError as exc:
        result["parse_error"] = str(exc)
    return result


def pareto(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    unique = sorted(set(points))
    return [p for p in unique if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in unique)]


def hypervolume_fraction(points: list[tuple[float, float]]) -> float:
    """Exact 2-D minimization HV normalized by the fixed reference rectangle."""
    if not points:
        return 0.0
    ref_error, ref_flops = HV_REFERENCE_POINT
    front = pareto(points)
    for error, flops in points:
        if not (math.isfinite(error) and math.isfinite(flops)) or error < 0 or flops < 0:
            raise ValueError(f"invalid EvoXBench objective point for hypervolume: {(error, flops)}")
        if error >= ref_error or flops >= ref_flops:
            raise ValueError(
                f"point {(error, flops)} is not strictly better than fixed EvoXBench HV reference "
                f"{HV_REFERENCE_POINT}; review the comparison protocol"
            )
    area, previous_flops = 0.0, ref_flops
    for error, flops in front:
        area += (ref_error - error) * (previous_flops - flops)
        previous_flops = flops
    return area / (ref_error * ref_flops)


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def hypervolume_boxplot_svg(path: Path, summaries: list[dict]) -> None:
    """Write horizontal min–max box plots for complete seeds in each budget."""
    groups = [("nsga2_budget_100", "100 unique"),
              ("nsga2_main", "1,000 unique")]
    values = {name: [float(row["hypervolume_fraction"]) for row in summaries
                     if row["config"] == name and row["status"] == "complete"]
              for name, _ in groups}
    all_values = [value for group in values.values() for value in group]
    if not all_values:
        return
    data_min, data_max = min(all_values), max(all_values)
    span = max(data_max - data_min, 0.01)
    x_min, x_max = max(0.0, data_min - 0.12 * span), min(1.0, data_max + 0.12 * span)
    if x_max <= x_min:
        x_max = x_min + 0.01
    left, right = 205.0, 745.0
    def xmap(value: float) -> float:
        return left + (right - left) * (value - x_min) / (x_max - x_min)
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="350">',
               '<rect width="100%" height="100%" fill="white"/>',
               '<g font-family="Arial,sans-serif" fill="#263445">',
               '<text x="430" y="30" text-anchor="middle" font-size="18">EvoXBench hypervolume fraction across seeds (min–max)</text>']
    for (name, label), y in zip(groups, (120, 225)):
        group = values[name]
        content.append(f'<text x="190" y="{y + 5}" text-anchor="end" font-size="14">{label}</text>')
        if not group:
            content.append(f'<text x="{(left + right) / 2:.1f}" y="{y + 5}" text-anchor="middle" font-size="13" fill="#64748b">no completed runs</text>')
            continue
        low, q1, median, q3, high = (min(group), _quantile(group, 0.25), _quantile(group, 0.5),
                                     _quantile(group, 0.75), max(group))
        xlow, xq1, xmed, xq3, xhigh = map(xmap, (low, q1, median, q3, high))
        content.append(f'<path d="M {xlow:.2f} {y} H {xq1:.2f} M {xq3:.2f} {y} H {xhigh:.2f}" stroke="#27364b" stroke-width="1.5"/>')
        content.append(f'<path d="M {xlow:.2f} {y - 13} V {y + 13} M {xhigh:.2f} {y - 13} V {y + 13}" stroke="#27364b" stroke-width="1.5"/>')
        content.append(f'<rect x="{xq1:.2f}" y="{y - 22}" width="{max(1.0, xq3 - xq1):.2f}" height="44" fill="#b9d2ff" stroke="#4c84ff" stroke-width="1.5"/>')
        content.append(f'<path d="M {xmed:.2f} {y - 22} V {y + 22}" stroke="#244fa8" stroke-width="3"/>')
        content.append(f'<text x="{xlow:.2f}" y="{y + 43}" text-anchor="middle" font-size="11">{low:.5f}</text>')
        content.append(f'<text x="{xhigh:.2f}" y="{y + 43}" text-anchor="middle" font-size="11">{high:.5f}</text>')
        content.append(f'<text x="{right}" y="{y + 5}" text-anchor="end" font-size="10" fill="#52657f">n={len(group)}</text>')
    content += [f'<text x="{left}" y="320" font-size="11">{x_min:.5f}</text>',
                f'<text x="{right}" y="320" text-anchor="end" font-size="11">{x_max:.5f}</text>',
                '<text x="475" y="340" text-anchor="middle" font-size="13">Normalized hypervolume (reference rectangle fraction)</text>',
                '</g></svg>']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(content), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def scatter_svg(path: Path, points: list[tuple[float, float]], title: str, flops_unit: str) -> None:
    if not points:
        return
    x0, x1 = min(p[0] for p in points), max(p[0] for p in points)
    y0, y1 = min(p[1] for p in points), max(p[1] for p in points)
    x1 = x1 if x1 > x0 else x0 + 1.0
    y1 = y1 if y1 > y0 else y0 + 1.0

    def xy(x: float, y: float) -> tuple[float, float]:
        return 80 + 570 * (x - x0) / (x1 - x0), 350 - 285 * (y - y0) / (y1 - y0)

    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="430">',
               '<rect width="100%" height="100%" fill="white"/>',
               '<g font-family="Arial,sans-serif" fill="#263445">',
               f'<text x="360" y="26" text-anchor="middle" font-size="17">{title}</text>',
               '<path d="M 80 65 V 350 H 650" fill="none" stroke="#334155"/>']
    front = set(pareto(points))
    for point in points:
        x, y = xy(*point)
        color, radius = ("#be123c", 3.2) if point in front else ("#2563eb", 2.2)
        content.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" opacity=".55"/>')
    content += [
        '<text x="365" y="400" text-anchor="middle" font-size="14">Validation error (minimize)</text>',
        f'<text transform="translate(20 210) rotate(-90)" text-anchor="middle" font-size="14">FLOPs ({flops_unit}, minimize)</text>',
        f'<text x="80" y="372" font-size="11">{x0:.4g}</text>',
        f'<text x="650" y="372" text-anchor="end" font-size="11">{x1:.4g}</text>',
        f'<text x="72" y="350" text-anchor="end" font-size="11">{y0:.4g}</text>',
        f'<text x="72" y="72" text-anchor="end" font-size="11">{y1:.4g}</text>',
        '</g></svg>',
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(content), encoding="utf-8")


def convergence_svg(path: Path, runs: list[dict], title: str, metric_index: int, ylabel: str) -> None:
    series = []
    for run in runs:
        values, best = [], float("inf")
        for record in run["generations"]:
            population = record.get("population_F", [])
            if population:
                best = min(best, min(float(row[metric_index]) for row in population))
                values.append((int(record["generation"]), best))
        if values:
            series.append(values)
    if not series:
        return
    xmax = max((x for run in series for x, _ in run), default=1) or 1
    ymin = min(y for run in series for _, y in run)
    ymax = max(y for run in series for _, y in run)
    ymax = ymax if ymax > ymin else ymin + 1.0
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="430">',
               '<rect width="100%" height="100%" fill="white"/>',
               '<g font-family="Arial,sans-serif" fill="#263445">',
               f'<text x="360" y="26" text-anchor="middle" font-size="17">{title}</text>',
               '<path d="M 80 65 V 350 H 650" fill="none" stroke="#334155"/>']
    for i, values in enumerate(series):
        coords = [f"{80 + 570*x/xmax:.2f},{350 - 285*(y-ymin)/(ymax-ymin):.2f}" for x, y in values]
        content.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{COLORS[i % len(COLORS)]}" stroke-width="1.1" opacity=".7"/>')
    content += [f'<text x="365" y="400" text-anchor="middle" font-size="14">Generation</text>',
                f'<text transform="translate(20 210) rotate(-90)" text-anchor="middle" font-size="14">{ylabel}</text>',
                f'<text x="72" y="350" text-anchor="end" font-size="11">{ymin:.4g}</text>',
                f'<text x="72" y="72" text-anchor="end" font-size="11">{ymax:.4g}</text>', '</g></svg>']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(content), encoding="utf-8")


def _source_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def analyze(config_dir: Path | None = None, results_root: Path | None = None) -> tuple[list[dict], list[dict]]:
    config_dir = (config_dir or ROOT / "configs/evoxbench").resolve()
    results_root = (results_root or ROOT / "results/evoxbench").resolve()
    summaries, aggregates, evaluations, fronts = [], [], [], []
    report = ["# EvoXBench C-10/MOP3 experimental results", "",
              "Project objectives: validation error (minimize), then FLOPs (minimize).",
              "This is a two-objective variant derived from the official three-objective task.",
              "The plotted Pareto sets are best-known among saved evaluations; no exact front is claimed.",
              f"Normalized hypervolume uses the fixed reference point (validation error={HV_REFERENCE_POINT[0]}, FLOPs={HV_REFERENCE_POINT[1]} MFLOPs) and is divided by the reference rectangle area.",
              "The same reference point is used for every seed and budget; it is not a fraction of an exact Pareto front.", ""]

    for config_path in sorted(config_dir.glob("*.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        name = config_path.stem
        raw_dir = (ROOT / config["output_dir"]).resolve()
        expected = [int(seed) for seed in config.get("seeds", [config.get("seed", 0)])]
        by_seed = {path.stem: read_run(path) for path in raw_dir.glob("seed_*.jsonl")} if raw_dir.exists() else {}
        complete_runs, all_points, local = [], [], []
        flops_unit = "MFLOPs"
        for seed in expected:
            run = by_seed.get(f"seed_{seed:02d}")
            final = (run or {}).get("final") or {}
            if run is None:
                status = "missing"
            elif run["parse_error"] or not final:
                status = "partial"
            else:
                status = "complete"
                complete_runs.append(run)
            header = (run or {}).get("header") or {}
            metadata = header.get("run_metadata", {})
            flops_unit = metadata.get("flops_unit", flops_unit)
            history = final.get("history", [])
            points = [(float(item["f1"]), float(item["f2"])) for item in history]
            all_points.extend(points if status == "complete" else [])
            front_points = set(pareto(points))
            for index, item in enumerate(history, 1):
                row = {"config": name, "seed": seed, "evaluation": index,
                       "validation_error": float(item["f1"]), "flops": float(item["f2"]),
                       "encoding": json.dumps(item.get("encoding", []), separators=(",", ":"))}
                evaluations.append(row)
                if (row["validation_error"], row["flops"]) in front_points:
                    fronts.append(dict(row))
            unique = int(final.get("achieved_unique", 0))
            cap_exceeded = bool(final) and unique > int(config["max_unique"])
            if cap_exceeded:
                status = "budget_exceeded"
            summary = {"config": name, "seed": seed, "status": status,
                       "target_unique": int(config["max_unique"]),
                       "achieved_unique": unique if final else "", "cap_exceeded": cap_exceeded,
                       "generations": final.get("generations_completed", ""),
                       "proposals": final.get("total_proposals", ""),
                       "stopped_by": final.get("stopped_by", ""),
                       "pareto_architectures": len(front_points),
                       "best_validation_error": min((p[0] for p in points), default=""),
                       "best_flops": min((p[1] for p in points), default=""),
                       "hv_reference_error": HV_REFERENCE_POINT[0],
                       "hv_reference_flops": HV_REFERENCE_POINT[1],
                       "hypervolume_fraction": hypervolume_fraction(points) if status == "complete" else "",
                       "source": _source_path(run["path"], ROOT) if run else ""}
            if run and run["parse_error"]:
                summary["source"] += f" ({run['parse_error']})"
            summaries.append(summary)
            local.append(summary)

        n_complete = sum(row["status"] == "complete" for row in local)
        n_partial = sum(row["status"] == "partial" for row in local)
        n_missing = sum(row["status"] == "missing" for row in local)
        n_over = sum(row["status"] == "budget_exceeded" for row in local)
        completed_counts = [int(row["achieved_unique"]) for row in local if row["status"] == "complete"]
        hv_values = [float(row["hypervolume_fraction"]) for row in local if row["status"] == "complete"]
        hv_mean = sum(hv_values) / len(hv_values) if hv_values else ""
        hv_sd = (math.sqrt(sum((value - hv_mean) ** 2 for value in hv_values) / (len(hv_values) - 1))
                 if len(hv_values) > 1 else (0.0 if hv_values else ""))
        aggregates.append({"config": name, "expected_seeds": len(expected),
                           "complete_seeds": n_complete, "partial_seeds": n_partial,
                           "missing_seeds": n_missing, "cap_exceeded_seeds": n_over,
                           "mean_unique_complete": sum(completed_counts) / n_complete if n_complete else "",
                           "mean_hypervolume_fraction": hv_mean, "std_hypervolume_fraction": hv_sd})
        report += [f"## `{name}`", "",
                   f"- Seeds: {n_complete}/{len(expected)} complete, {n_partial} partial, {n_missing} missing, {n_over} over budget.",
                   f"- Unique-architecture budget: {config['max_unique']}; configured population: {config['mu']}.",
                   f"- FLOPs unit recorded in logs: `{flops_unit}`."]
        if hv_values:
            report.append(f"- Normalized hypervolume: mean={hv_mean:.6f}, sample SD={hv_sd:.6f} across {len(hv_values)} complete seeds.")
        if n_complete != len(expected) or n_over:
            report.append("- Status: **incomplete or budget-noncompliant**.")
        else:
            report.append("- Status: **all configured seeds completed within budget**.")
        report.append("")
        if all_points:
            figure_dir = results_root / "figures"
            suffix = "complete" if n_complete == len(expected) and not n_over else "partial"
            title = f"{name}: evaluated architectures ({suffix}; {n_complete}/{len(expected)} seeds)"
            scatter_svg(figure_dir / f"{name}_pareto.svg", all_points, title, flops_unit)
            convergence_svg(figure_dir / f"{name}_validation_convergence.svg", complete_runs,
                            f"{name}: best validation error ({suffix})", 0, "Validation error")
            convergence_svg(figure_dir / f"{name}_flops_convergence.svg", complete_runs,
                            f"{name}: best FLOPs ({suffix})", 1, f"FLOPs ({flops_unit})")

    hypervolume_boxplot_svg(results_root / "figures/evoxbench_hypervolume_boxplot.svg", summaries)

    write_csv(results_root / "processed/per_seed_results.csv", summaries,
              ["config", "seed", "status", "target_unique", "achieved_unique", "cap_exceeded",
               "generations", "proposals", "stopped_by", "pareto_architectures",
               "best_validation_error", "best_flops", "hv_reference_error", "hv_reference_flops",
               "hypervolume_fraction", "source"])
    write_csv(results_root / "processed/aggregate_metrics.csv", aggregates,
              ["config", "expected_seeds", "complete_seeds", "partial_seeds", "missing_seeds",
               "cap_exceeded_seeds", "mean_unique_complete", "mean_hypervolume_fraction",
               "std_hypervolume_fraction"])
    write_csv(results_root / "processed/evaluation_history.csv", evaluations,
              ["config", "seed", "evaluation", "validation_error", "flops", "encoding"])
    write_csv(results_root / "processed/pareto_solutions.csv", fronts,
              ["config", "seed", "evaluation", "validation_error", "flops", "encoding"])
    report += ["## Artifacts", "", "Processed tables are in `processed/`; SVG figures are in `figures/`.",
               "`figures/evoxbench_hypervolume_boxplot.svg` shows per-seed hypervolume distributions by budget.",
               "A final report requires all agreed seeds and configurations to finish within budget."]
    report_path = results_root / "report/EvoXBench_Experimental_Report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    return summaries, aggregates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs/evoxbench")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/evoxbench")
    args = parser.parse_args()
    _, aggregate = analyze(args.config_dir, args.results_dir)
    for row in aggregate:
        print(f"{row['config']}: complete={row['complete_seeds']}/{row['expected_seeds']} "
              f"partial={row['partial_seeds']} missing={row['missing_seeds']} "
              f"over_budget={row['cap_exceeded_seeds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
