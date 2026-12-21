from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.stats import rankdata, wilcoxon

from analysis.metrics import (
    hypervolume_2d,
    hv_fraction,
    igd,
    load_exact,
    non_dominated,
    scale,
)

REF_POINT = (1.1, 1.1)
VARIANTS = ("main", "mutation_off")


@dataclass(frozen=True)
class RunSummary:
    variant: str
    seed: int
    initial_population_hash: str
    final_hv: float
    final_hv_fraction: float
    final_igd: float
    best_f1: float
    min_f2: float
    front_size: int
    n_generations: int
    n_infeasible_total: int
    has_population_violations: bool
    front_source: str


def compute_hv_2d(front_f: list[list[float]], ref: tuple[float, float] = REF_POINT) -> float:
    """Exact 2D minimization hypervolume relative to `ref` using non-dominated pruning."""
    ref_x, ref_y = ref
    pts = [
        (float(p[0]), float(p[1]))
        for p in front_f
        if len(p) >= 2 and math.isfinite(p[0]) and math.isfinite(p[1]) and p[0] < ref_x and p[1] < ref_y
    ]
    if not pts:
        return 0.0

    pts.sort(key=lambda t: (t[0], t[1]))
    nd: list[tuple[float, float]] = []
    best_y = math.inf
    for x, y in pts:
        if y < best_y:
            nd.append((x, y))
            best_y = y

    hv = 0.0
    prev_y = ref_y
    for x, y in nd:
        hv += (ref_x - x) * (prev_y - y)
        prev_y = y
    return float(hv)


def _classify_record(rec: dict[str, Any]) -> str:
    explicit = rec.get("type") or rec.get("record_type")
    if explicit in {"header", "generation", "final"}:
        return str(explicit)
    if "initial_population_hash" in rec:
        return "header"
    if "achieved_unique" in rec or "stopped_by" in rec:
        return "final"
    if "generation" in rec and "population" in rec:
        return "generation"
    raise ValueError(f"Unrecognized JSONL record keys: {sorted(rec.keys())}")


def load_reference_space(
    exact_json: Path | None,
    lookup_csv: Path | None,
) -> tuple[Any, dict[str, float]]:
    """Load exact front and min-max scaling bounds from exact JSON or lookup CSV."""
    if exact_json is not None and exact_json.exists():
        return load_exact(exact_json)
    if lookup_csv is not None and lookup_csv.exists():
        pts: list[list[float]] = []
        with lookup_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                f1 = float(row.get("val_error", row.get("f1")))
                f2 = float(row.get("flops", row.get("f2")))
                pts.append([f1, f2])
        arr = np.asarray(pts, dtype=float)
        if len(arr) == 0:
            raise ValueError(f"Lookup CSV is empty: {lookup_csv}")
        ranges = {
            "f1_min": float(arr[:, 0].min()),
            "f1_max": float(arr[:, 0].max()),
            "f2_min": float(arr[:, 1].min()),
            "f2_max": float(arr[:, 1].max()),
        }
        return non_dominated(arr), ranges
    raise FileNotFoundError(
        f"Need an exact-front JSON ({exact_json}) or lookup CSV ({lookup_csv}) for scaled HV/IGD."
    )


def load_run_jsonl(
    path: Path,
    variant: str,
    seed: int,
    *,
    exact_front: Any,
    ranges: dict[str, float],
) -> RunSummary:
    header_hash: str | None = None
    final_record: dict[str, Any] | None = None
    last_gen_front_f: list[list[float]] | None = None
    n_generations = 0
    n_infeasible_total = 0
    has_population_violations = False

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = _classify_record(rec)
            if rtype == "header":
                header_hash = str(rec.get("initial_population_hash", ""))
            elif rtype == "generation":
                n_generations += 1
                if "n_infeasible" in rec and rec["n_infeasible"] is not None:
                    n_infeasible_total += int(rec["n_infeasible"])
                if "population_violations" in rec and rec["population_violations"] is not None:
                    has_population_violations = True
                if isinstance(rec.get("front_F"), list):
                    last_gen_front_f = rec["front_F"]
            elif rtype == "final":
                final_record = rec
                if "n_infeasible" in rec and rec["n_infeasible"] is not None:
                    n_infeasible_total = max(n_infeasible_total, int(rec["n_infeasible"]))
            else:
                raise ValueError(f"{path}:{line_no}: unexpected record type {rtype!r}")

    if header_hash is None:
        raise ValueError(f"{path}: missing 'header' record")
    if final_record is None:
        raise ValueError(f"{path}: missing 'final' record")

    if isinstance(final_record.get("front_F"), list):
        front_f = final_record["front_F"]
        front_source = "final.front_F"
    elif last_gen_front_f is not None:
        front_f = last_gen_front_f
        front_source = "last_generation.front_F"
    else:
        front_f = []
        front_source = "empty"

    f1_vals = [float(p[0]) for p in front_f if len(p) >= 2 and math.isfinite(p[0])]
    f2_vals = [float(p[1]) for p in front_f if len(p) >= 2 and math.isfinite(p[1])]
    valid_pts = [
        [float(p[0]), float(p[1])]
        for p in front_f
        if len(p) >= 2 and math.isfinite(p[0]) and math.isfinite(p[1])
    ]
    if valid_pts:
        scaled_pts = scale(valid_pts, ranges)
        final_hv = hypervolume_2d(scaled_pts, REF_POINT)
        final_hv_frac = hv_fraction(valid_pts, exact_front, ranges, REF_POINT)
        final_igd = igd(valid_pts, exact_front, ranges)
    else:
        final_hv = 0.0
        final_hv_frac = 0.0
        final_igd = math.nan

    return RunSummary(
        variant=variant,
        seed=seed,
        initial_population_hash=header_hash,
        final_hv=final_hv,
        final_hv_fraction=final_hv_frac,
        final_igd=final_igd,
        best_f1=min(f1_vals) if f1_vals else math.nan,
        min_f2=min(f2_vals) if f2_vals else math.nan,
        front_size=len(front_f),
        n_generations=n_generations,
        n_infeasible_total=n_infeasible_total,
        has_population_violations=has_population_violations,
        front_source=front_source,
    )


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def verify_lookup_exists(lookup_csv: Path | None) -> None:
    if lookup_csv is not None and not lookup_csv.exists():
        raise FileNotFoundError(f"Lookup CSV not found: {lookup_csv}")


def _rank_biserial(diff: np.ndarray) -> float:
    nz = diff[diff != 0.0]
    if len(nz) == 0:
        return 0.0
    ranks = rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    total = w_plus + w_minus
    return (w_plus - w_minus) / total if total > 0 else 0.0


def analyze_runs(
    raw_dir: Path,
    out_dir: Path,
    seeds: list[int],
    lookup_csv: Path | None,
    exact_json: Path | None = Path("results/processed/exact/cifar10.json"),
) -> None:
    verify_lookup_exists(lookup_csv)
    exact_front, ranges = load_reference_space(exact_json, lookup_csv)
    by_variant: dict[str, dict[int, RunSummary]] = {v: {} for v in VARIANTS}

    for variant in VARIANTS:
        for seed in seeds:
            path = raw_dir / variant / f"seed_{seed:02d}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Missing log file: {path}")
            by_variant[variant][seed] = load_run_jsonl(
                path, variant, seed, exact_front=exact_front, ranges=ranges
            )

    mismatches: list[str] = []
    for seed in seeds:
        h_main = by_variant["main"][seed].initial_population_hash
        h_mut = by_variant["mutation_off"][seed].initial_population_hash
        if not h_main or h_main != h_mut:
            mismatches.append(f"seed_{seed:02d}: main={h_main!r} vs mutation_off={h_mut!r}")
    if mismatches:
        raise ValueError(
            "initial_population_hash mismatch across paired runs:\n  " + "\n  ".join(mismatches)
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "summary_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "variant",
            "seed",
            "initial_population_hash",
            "final_hv",
            "final_hv_fraction",
            "final_igd",
            "best_f1",
            "min_f2",
            "front_size",
            "n_generations",
            "n_infeasible_total",
            "has_population_violations",
            "front_source",
        ])
        for variant in VARIANTS:
            for seed in seeds:
                r = by_variant[variant][seed]
                writer.writerow([
                    r.variant,
                    r.seed,
                    r.initial_population_hash,
                    f"{r.final_hv:.8f}",
                    f"{r.final_hv_fraction:.8f}",
                    "nan" if math.isnan(r.final_igd) else f"{r.final_igd:.8f}",
                    "nan" if math.isnan(r.best_f1) else f"{r.best_f1:.8f}",
                    "nan" if math.isnan(r.min_f2) else f"{r.min_f2:.8f}",
                    r.front_size,
                    r.n_generations,
                    r.n_infeasible_total,
                    int(r.has_population_violations),
                    r.front_source,
                ])

    metric_specs = [
        ("final_hv_fraction", lambda r: r.final_hv_fraction),
        ("final_igd", lambda r: r.final_igd),
        ("best_f1", lambda r: r.best_f1),
        ("min_f2", lambda r: r.min_f2),
    ]
    raw_p: list[float] = []
    rows: list[tuple[str, int, int, float, float, float, float, bool]] = []

    for name, getter in metric_specs:
        a = np.array([getter(by_variant["main"][s]) for s in seeds], dtype=float)
        b = np.array([getter(by_variant["mutation_off"][s]) for s in seeds], dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        a_m, b_m = a[mask], b[mask]
        if len(a_m) == 0:
            n_nz, stat, p_val, med_diff, r_rb, identical = 0, math.nan, math.nan, math.nan, math.nan, False
        else:
            diff = a_m - b_m
            n_nz = int(np.count_nonzero(diff))
            med_diff = float(np.median(diff))
            r_rb = _rank_biserial(diff)
            if n_nz == 0:
                stat, p_val, identical = 0.0, 1.0, True
            else:
                res = wilcoxon(
                    a_m,
                    b_m,
                    zero_method="wilcox",
                    alternative="two-sided",
                    method="approx",
                    correction=False,
                )
                stat, p_val, identical = float(res.statistic), float(res.pvalue), False
        raw_p.append(1.0 if math.isnan(p_val) else p_val)
        rows.append((name, int(len(a_m)), n_nz, stat, p_val, med_diff, r_rb, identical))

    adj_p = holm_bonferroni(raw_p)
    wilcoxon_path = out_dir / "wilcoxon_results.csv"
    with wilcoxon_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "metric",
            "n_pairs",
            "n_nonzero",
            "statistic",
            "p_value",
            "p_holm_bonferroni",
            "median_diff_main_minus_mut_off",
            "rank_biserial",
            "identical",
        ])
        for (name, n_pairs, n_nz, stat, p_val, med_diff, r_rb, identical), p_adj in zip(rows, adj_p):
            writer.writerow([
                name,
                n_pairs,
                n_nz,
                "nan" if math.isnan(stat) else f"{stat:.6g}",
                "nan" if math.isnan(p_val) else f"{p_val:.6g}",
                f"{p_adj:.6g}",
                "nan" if math.isnan(med_diff) else f"{med_diff:.8f}",
                "nan" if math.isnan(r_rb) else f"{r_rb:.6g}",
                int(identical),
            ])

    print(f"C1 analysis OK | pairs={len(seeds)} | metrics={metrics_path} | wilcoxon={wilcoxon_path}")


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze B3 C1 logs per repo JSONL schema.")
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/processed/c1_b3"))
    parser.add_argument("--seeds", type=str, default="0-29")
    parser.add_argument("--lookup-csv", type=Path, default=Path("data/exhaustive_lookup.csv"))
    parser.add_argument("--exact-json", type=Path, default=Path("results/processed/exact/cifar10.json"))
    args = parser.parse_args()
    analyze_runs(args.raw_dir, args.out_dir, parse_seeds(args.seeds), args.lookup_csv, args.exact_json)


if __name__ == "__main__":
    main()