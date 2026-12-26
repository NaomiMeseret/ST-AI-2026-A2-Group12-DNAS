"""Summarize saved NAS-Bench-301 runs and create report figures."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COLORS = ["#2563eb", "#0f766e", "#9333ea", "#c2410c", "#be123c", "#4d7c0f"]
# Shared fixed point for all NAS-Bench-301 methods, seeds, and budgets.
# Coordinates are validation-error fraction and MFLOPs. Keep this unchanged
# when adding methods; points outside it require a comparison-protocol review.
HV_REFERENCE_POINT = (0.10, 250.0)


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
    for error, flops in points:
        if not (math.isfinite(error) and math.isfinite(flops)) or error < 0 or flops < 0:
            raise ValueError(f"invalid objective point for hypervolume: {(error, flops)}")
        if error >= ref_error or flops >= ref_flops:
            raise ValueError(
                f"point {(error, flops)} is not strictly better than fixed HV reference "
                f"{HV_REFERENCE_POINT}; review the comparison protocol"
            )
    area = 0.0
    previous_flops = ref_flops
    for error, flops in pareto(points):
        area += (ref_error - error) * (previous_flops - flops)
        previous_flops = flops
    return area / (ref_error * ref_flops)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def scatter_svg(path: Path, points: list[tuple[float, float]], title: str) -> None:
    if not points:
        return
    x0, x1 = min(p[0] for p in points), max(p[0] for p in points)
    y0, y1 = min(p[1] for p in points), max(p[1] for p in points)
    x1 = x1 if x1 > x0 else x0 + 1
    y1 = y1 if y1 > y0 else y0 + 1
    def xy(x, y):
        return 80 + 570 * (x - x0) / (x1 - x0), 350 - 285 * (y - y0) / (y1 - y0)
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="430">',
               '<rect width="100%" height="100%" fill="white"/>',
               '<g font-family="Arial,sans-serif" fill="#263445">',
               f'<text x="360" y="26" text-anchor="middle" font-size="17">{title}</text>',
               '<path d="M 80 65 V 350 H 650" fill="none" stroke="#334155"/>']
    for x, y in points:
        px, py = xy(x, y)
        content.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.2" fill="#2563eb" opacity=".45"/>')
    front = pareto(points)
    for x, y in front:
        px, py = xy(x, y)
        content.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.3" fill="#be123c"/>')
    content += [f'<text x="365" y="400" text-anchor="middle" font-size="14">Validation error (minimize)</text>',
                '<text transform="translate(20 210) rotate(-90)" text-anchor="middle" font-size="14">FLOPs (MFLOPs, minimize)</text>',
                f'<text x="80" y="372" font-size="11">{x0:.4g}</text>',
                f'<text x="650" y="372" text-anchor="end" font-size="11">{x1:.4g}</text>',
                f'<text x="72" y="350" text-anchor="end" font-size="11">{y0:.4g}</text>',
                f'<text x="72" y="72" text-anchor="end" font-size="11">{y1:.4g}</text>',
                '</g></svg>']
    path.write_text('\n'.join(content), encoding="utf-8")


def convergence_svg(path: Path, runs: list[dict], title: str, metric_index: int, ylabel: str) -> None:
    series = []
    for run in runs:
        if run["final"] is None:
            continue
        values = []
        best = float("inf")
        for record in run["generations"]:
            population = record.get("population_F", [])
            if not population:
                continue
            best = min(best, min(float(row[metric_index]) for row in population))
            values.append((int(record["generation"]), best))
        if values:
            series.append(values)
    if not series:
        return
    xmax = max(x for run in series for x, _ in run) or 1
    ymin = min(y for run in series for _, y in run)
    ymax = max(y for run in series for _, y in run)
    ymax = ymax if ymax > ymin else ymin + 1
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
                f'<text x="72" y="72" text-anchor="end" font-size="11">{ymax:.4g}</text>',
                '</g></svg>']
    path.write_text('\n'.join(content), encoding="utf-8")


def hypervolume_svg(path: Path, summaries: list[dict]) -> None:
    """Plot per-seed normalized HV and mean +/- sample SD by unique budget."""
    budget_configs = [
        ("nsga2_budget_100", "100"),
        ("nsga2_main", "1,000"),
        ("nsga2_budget_5000", "5,000"),
    ]
    points_by_config = {
        name: [float(row["hypervolume_fraction"]) for row in summaries
               if row["config"] == name and row["status"] == "complete"]
        for name, _ in budget_configs
    }
    present = [value for values in points_by_config.values() for value in values]
    ymax = max(0.35, max(present, default=0.0) * 1.2)
    ymax = min(1.0, ymax)
    x_positions = (180, 360, 540)
    def xy_y(value: float) -> float:
        return 350 - 270 * value / ymax
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="430">',
               '<rect width="100%" height="100%" fill="white"/>',
               '<g font-family="Arial,sans-serif" fill="#263445">',
               '<text x="360" y="26" text-anchor="middle" font-size="17">NAS-Bench-301 normalized hypervolume by budget</text>',
               '<path d="M 80 65 V 350 H 650" fill="none" stroke="#334155"/>']
    for tick in range(0, 4):
        value = ymax * tick / 3
        y = xy_y(value)
        content.append(f'<path d="M 80 {y:.2f} H 650" stroke="#e2e8f0"/>')
        content.append(f'<text x="70" y="{y + 4:.2f}" text-anchor="end" font-size="11">{value:.3f}</text>')
    for (name, label), x in zip(budget_configs, x_positions):
        values = points_by_config[name]
        content.append(f'<text x="{x}" y="375" text-anchor="middle" font-size="12">{label} unique evaluations</text>')
        if not values:
            content.append(f'<text x="{x}" y="210" text-anchor="middle" font-size="12" fill="#64748b">no runs</text>')
            continue
        mean = sum(values) / len(values)
        sd = (math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
              if len(values) > 1 else 0.0)
        for index, value in enumerate(values):
            jitter = ((index % 9) - 4) * 4
            content.append(f'<circle cx="{x + jitter}" cy="{xy_y(value):.2f}" r="2.4" fill="#2563eb" opacity=".45"/>')
        top, bottom = xy_y(min(ymax, mean + sd)), xy_y(max(0.0, mean - sd))
        content.append(f'<path d="M {x} {top:.2f} V {bottom:.2f} M {x - 8} {top:.2f} H {x + 8} M {x - 8} {bottom:.2f} H {x + 8}" stroke="#be123c" stroke-width="2"/>')
        content.append(f'<circle cx="{x}" cy="{xy_y(mean):.2f}" r="5" fill="#be123c"/>')
        content.append(f'<text x="{x}" y="{xy_y(mean) - 12:.2f}" text-anchor="middle" font-size="11">mean {mean:.3f} +/- {sd:.3f}</text>')
    content += ['<text transform="translate(20 210) rotate(-90)" text-anchor="middle" font-size="14">Normalized hypervolume</text>',
                '<text x="365" y="410" text-anchor="middle" font-size="12">Unique architecture budget per seed</text>',
                '</g></svg>']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(content), encoding="utf-8")


def analyze(extra_output_dirs: dict[str, Path] | None = None) -> tuple[list[dict], list[dict]]:
    out = ROOT / "results/nasbench301"
    summaries, aggregate = [], []
    evaluation_rows, front_rows = [], []
    report_lines = ["# NAS-Bench-301 results", "",
                    "Objective order for every run: validation error (minimize), then FLOPs in MFLOPs (minimize).",
                    "Validation error is derived from the official surrogate's predicted validation accuracy.",
                    f"Hypervolume is the exact 2-D dominated area normalized by fixed reference "
                    f"(validation error={HV_REFERENCE_POINT[0]}, FLOPs={HV_REFERENCE_POINT[1]} MFLOPs).",
                    "Use the same reference for every method, seed, and budget; an exact Pareto front is not required.", ""]
    for config_path in sorted((ROOT / "configs/nasbench301").glob("*.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        name = config_path.stem
        raw_dir = ROOT / config["output_dir"]
        expected = [int(seed) for seed in config.get("seeds", [config.get("seed", 0)])]
        by_seed = {p.stem: read_run(p) for p in raw_dir.glob("seed_*.jsonl")} if raw_dir.exists() else {}
        for extra_dir in (extra_output_dirs or {}).get(name, []):
            if extra_dir.exists():
                for path in extra_dir.glob("seed_*.jsonl"):
                    # An explicitly supplied fresh run replaces a partial or
                    # stale default-path file for the same seed.
                    by_seed[path.stem] = read_run(path)
        complete = []
        all_points = []
        local = []
        for seed in expected:
            run = by_seed.get(f"seed_{seed:02d}")
            if run is None:
                status = "missing"
                final = {}
            else:
                final = run["final"] or {}
                status = "complete" if final and not run["parse_error"] else "partial"
                if status == "complete":
                    complete.append(run)
                    all_points.extend((float(r["f1"]), float(r["f2"])) for r in final.get("history", []))
            unique = int(final.get("achieved_unique", 0))
            cap_exceeded = bool(final) and unique > int(config["max_unique"])
            points = [(float(r["f1"]), float(r["f2"])) for r in final.get("history", [])]
            front = pareto(points)
            hv_fraction = hypervolume_fraction(points) if status == "complete" else ""
            for index, item in enumerate(final.get("history", []), 1):
                evaluation_rows.append({"config": name, "seed": seed, "evaluation": index,
                                        "validation_error": item["f1"], "flops_millions": item["f2"],
                                        "encoding": json.dumps(item.get("encoding", []), separators=(",", ":"))})
            front_points = set(front)
            for index, item in enumerate(final.get("history", []), 1):
                point = (float(item["f1"]), float(item["f2"]))
                if point in front_points:
                    front_rows.append({"config": name, "seed": seed, "evaluation": index,
                                       "validation_error": point[0], "flops_millions": point[1],
                                       "encoding": json.dumps(item.get("encoding", []), separators=(",", ":"))})
            row = {"config": name, "seed": seed, "status": status,
                   "target_unique": config["max_unique"], "achieved_unique": unique or "",
                   "cap_exceeded": cap_exceeded,
                   "generations": final.get("generations_completed", ""),
                   "proposals": final.get("total_proposals", ""),
                   "stopped_by": final.get("stopped_by", ""),
                   "pareto_architectures": len(front),
                   "best_validation_error": min((p[0] for p in points), default=""),
                   "best_flops_millions": min((p[1] for p in points), default=""),
                   "hv_reference_error": HV_REFERENCE_POINT[0],
                   "hv_reference_flops_millions": HV_REFERENCE_POINT[1],
                   "hypervolume_fraction": hv_fraction,
                   "source": str(run["path"].relative_to(ROOT)) if run else ""}
            if run and run["parse_error"]:
                row["status"] = "partial"
                row["source"] += f" ({run['parse_error']})"
            summaries.append(row)
            local.append(row)
        finished = sum(r["status"] == "complete" for r in local)
        over = sum(r["cap_exceeded"] for r in local)
        hv_values = [float(r["hypervolume_fraction"]) for r in local if r["status"] == "complete"]
        hv_mean = sum(hv_values) / len(hv_values) if hv_values else ""
        hv_sd = (math.sqrt(sum((value - hv_mean) ** 2 for value in hv_values) / (len(hv_values) - 1))
                 if len(hv_values) > 1 else (0.0 if hv_values else ""))
        aggregate.append({"config": name, "expected_seeds": len(expected), "complete_seeds": finished,
                          "partial_seeds": sum(r["status"] == "partial" for r in local),
                          "missing_seeds": sum(r["status"] == "missing" for r in local),
                          "cap_exceeded_seeds": over,
                          "mean_unique_complete": (sum(int(r["achieved_unique"]) for r in local if r["status"] == "complete") / finished) if finished else "",
                          "mean_hypervolume_fraction": hv_mean,
                          "std_hypervolume_fraction": hv_sd})
        report_lines += [f"## `{name}`", "",
                         f"- Seeds complete: {finished}/{len(expected)}; partial: {aggregate[-1]['partial_seeds']}; missing: {aggregate[-1]['missing_seeds']}.",
                         f"- Configured unique-architecture limit: {config['max_unique']}; completed runs exceeding it: {over}."]
        if finished:
            report_lines.append(f"- Completed-run unique count range: {min(int(r['achieved_unique']) for r in local if r['status'] == 'complete')}–{max(int(r['achieved_unique']) for r in local if r['status'] == 'complete')}.")
        if finished:
            report_lines.append(f"- Normalized hypervolume: mean={hv_mean:.6f}, sample SD={hv_sd:.6f} across {finished} complete seeds.")
        if finished < len(expected) or over:
            report_lines.append("- Status: **incomplete or budget-noncompliant**; do not present this configuration as a completed benchmark experiment.")
        else:
            report_lines.append("- Status: **complete and within the configured unique budget**.")
        report_lines.append("")
        if all_points:
            figure_dir = out / "figures"
            figure_dir.mkdir(parents=True, exist_ok=True)
            suffix = "partial" if finished < len(expected) or over else "complete"
            title_suffix = f" ({suffix}; {finished}/{len(expected)} seeds)"
            scatter_svg(figure_dir / f"{name}_pareto.svg", all_points,
                        f"{name}: evaluated architectures{title_suffix}")
            convergence_svg(figure_dir / f"{name}_validation_convergence.svg", complete,
                            f"{name}: best validation error{title_suffix}", 0, "Validation error")
            convergence_svg(figure_dir / f"{name}_flops_convergence.svg", complete,
                            f"{name}: best FLOPs{title_suffix}", 1, "FLOPs (MFLOPs)")
    by_config_seed = {
        name: {int(row["seed"]): float(row["hypervolume_fraction"])
               for row in summaries if row["config"] == name and row["status"] == "complete"}
        for name in ("nsga2_budget_100", "nsga2_main")
    }
    low_budget, main_budget = by_config_seed.values()
    common_seeds = sorted(set(low_budget) & set(main_budget))
    if common_seeds:
        paired_gains = [main_budget[seed] - low_budget[seed] for seed in common_seeds]
        gain_mean = sum(paired_gains) / len(paired_gains)
        gain_sd = (math.sqrt(sum((gain - gain_mean) ** 2 for gain in paired_gains) / (len(paired_gains) - 1))
                   if len(paired_gains) > 1 else 0.0)
        report_lines += ["## Matched-seed budget comparison", "",
                         f"For the {len(common_seeds)} shared NSGA-II seeds, the 1,000-evaluation budget's normalized HV gain over the 100-evaluation budget averaged {gain_mean:.6f} (sample SD {gain_sd:.6f}).",
                         "This compares budgets for NSGA-II; it is not a comparison between different algorithms.", ""]

    hypervolume_svg(out / "figures/hypervolume_by_budget.svg", summaries)

    fields = ["config", "seed", "status", "target_unique", "achieved_unique", "cap_exceeded",
              "generations", "proposals", "stopped_by", "pareto_architectures",
              "best_validation_error", "best_flops_millions", "hv_reference_error",
              "hv_reference_flops_millions", "hypervolume_fraction", "source"]
    write_csv(out / "processed/per_seed_results.csv", summaries, fields)
    write_csv(out / "processed/aggregate_metrics.csv", aggregate,
              ["config", "expected_seeds", "complete_seeds", "partial_seeds", "missing_seeds",
               "cap_exceeded_seeds", "mean_unique_complete", "mean_hypervolume_fraction",
               "std_hypervolume_fraction"])
    write_csv(out / "processed/evaluation_history.csv", evaluation_rows,
              ["config", "seed", "evaluation", "validation_error", "flops_millions", "encoding"])
    write_csv(out / "processed/pareto_solutions.csv", front_rows,
              ["config", "seed", "evaluation", "validation_error", "flops_millions", "encoding"])
    (out / "report").mkdir(parents=True, exist_ok=True)
    report_lines += ["## Artifacts", "", "Per-seed and configuration summaries are in `processed/`.",
                     "Figures are in `figures/`. Partial figures are labeled and include complete logs only.",
                     "An algorithm comparison requires complete results for all compared methods under the same budgets and this same fixed reference point.",
                     "A final report requires all agreed seeds and configurations to finish within their configured budgets."]
    (out / "report/NASBench301_Experimental_Report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return summaries, aggregate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-output-dir", action="append", default=[], metavar="CONFIG=PATH",
                        help="also read seed logs from a second directory, e.g. nsga2_main=results/.../completion")
    args = parser.parse_args()
    extra_dirs: dict[str, list[Path]] = {}
    for value in args.extra_output_dir:
        if "=" not in value:
            parser.error("--extra-output-dir must have the form CONFIG=PATH")
        name, path = value.split("=", 1)
        extra_dirs.setdefault(name, []).append((ROOT / path).resolve())
    _, aggregate = analyze(extra_dirs)
    for row in aggregate:
        print(f"{row['config']}: complete={row['complete_seeds']}/{row['expected_seeds']} "
              f"partial={row['partial_seeds']} missing={row['missing_seeds']} "
              f"over_cap={row['cap_exceeded_seeds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
