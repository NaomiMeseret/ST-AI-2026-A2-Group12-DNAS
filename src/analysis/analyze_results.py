"""Result processing and statistical analysis for discrete NSGA-II on NAS-Bench-201."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REF_POINT: tuple[float, float] = (1.1, 1.1)
EXPECTED_SPACE_SIZE: int = 15625
DEFAULT_VARIANTS: tuple[str, ...] = ("main", "mutation_off")


@dataclass
class SummaryStats:
    n: int
    median: float
    q1: float
    q3: float
    iqr: float
    ci95_low: float
    ci95_high: float


@dataclass
class ComparisonTestResult:
    test_name: str
    statistic: float | None
    p_value: float | None
    paired_seeds_verified: int
    total_seeds_compared: int
    alternative: str
    zero_method: str | None
    p_value_method: str
    note: str


def _to_error_fraction(val_acc_or_error: float) -> float:
    """Ensure error is a fraction in [0, 1] rather than percentage points."""
    val = float(val_acc_or_error)
    return val / 100.0 if val > 1.0 else val


def load_nasbench201_table(
    pth_path: Path,
    dataset: str = "cifar10-valid",
    hp: str = "12",
) -> tuple[np.ndarray, np.ndarray]:
    """Load (error_15625, flops_15625) across all 15,625 NAS-Bench-201 entries."""
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to read NAS-Bench-201 .pth files directly; "
            "pass --precomputed-csv instead if not using PyTorch."
        ) from exc

    raw = torch.load(pth_path, map_location="cpu", weights_only=False)
    arch_entries: list[Any] = []
    if isinstance(raw, dict):
        if "arch_index" in raw and isinstance(raw["arch_index"], dict):
            idx_to_key = {v: k for k, v in raw["arch_index"].items()}
            for i in range(len(idx_to_key)):
                key = idx_to_key[i]
                if key in raw:
                    arch_entries.append(raw[key])
        if not arch_entries:
            for _, v in raw.items():
                if isinstance(v, dict) and ("cost_info" in v or "flop" in v or "flops" in v):
                    arch_entries.append(v)

    errors: list[float] = []
    flops_list: list[float] = []

    for entry in arch_entries:
        if not isinstance(entry, dict):
            continue

        acc: float | None = None
        if "val_acc" in entry:
            acc = float(entry["val_acc"])
        elif "eval_acc1es" in entry and isinstance(entry["eval_acc1es"], dict):
            for key_cand in (f"{dataset}@{hp}", "x-valid@12", "ori-test@200"):
                if key_cand in entry["eval_acc1es"]:
                    val = entry["eval_acc1es"][key_cand]
                    acc = float(val[-1] if isinstance(val, (list, tuple)) else val)
                    break
            if acc is None and entry["eval_acc1es"]:
                first_val = next(iter(entry["eval_acc1es"].values()))
                acc = float(first_val[-1] if isinstance(first_val, (list, tuple)) else first_val)

        flop: float | None = None
        if "flops" in entry:
            flop = float(entry["flops"])
        elif "flop" in entry:
            flop = float(entry["flop"])
        elif "cost_info" in entry and isinstance(entry["cost_info"], dict):
            for f_key in ("flops", "FLOP", "params"):
                if f_key in entry["cost_info"]:
                    flop = float(entry["cost_info"][f_key])
                    break

        if acc is not None and flop is not None:
            err = acc if (acc <= 1.0 and "err" in str(entry)) else (
                1.0 - (acc / 100.0 if acc > 1.0 else acc)
            )
            errors.append(_to_error_fraction(err))
            flops_list.append(flop)

    if len(errors) != EXPECTED_SPACE_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_SPACE_SIZE} NAS-Bench-201 entries from {pth_path}, "
            f"but parsed {len(errors)}."
        )

    return np.asarray(errors, dtype=np.float64), np.asarray(flops_list, dtype=np.float64)


def normalize_objectives(
    err: np.ndarray,
    flops: np.ndarray,
    err_min: float,
    err_max: float,
    flops_min: float,
    flops_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Min-max normalize error and FLOPs to [0, 1] using global 15,625-entry bounds."""
    err_span = err_max - err_min
    flops_span = flops_max - flops_min
    norm_err = np.zeros_like(err, dtype=np.float64) if err_span == 0.0 else (err - err_min) / err_span
    norm_flops = (
        np.zeros_like(flops, dtype=np.float64)
        if flops_span == 0.0
        else (flops - flops_min) / flops_span
    )
    return np.clip(norm_err, 0.0, 1.0), np.clip(norm_flops, 0.0, 1.0)


def pareto_front_2d_min(points: np.ndarray) -> np.ndarray:
    """Return non-dominated points for bi-objective minimization (lower is better)."""
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts_sorted = pts[order]
    nd_rows: list[np.ndarray] = []
    best_f2 = math.inf
    for row in pts_sorted:
        if float(row[1]) < best_f2:
            nd_rows.append(row)
            best_f2 = float(row[1])
    return np.asarray(nd_rows, dtype=np.float64)


def hypervolume_2d_min(
    points: np.ndarray,
    ref_point: tuple[float, float] = REF_POINT,
) -> float:
    """Compute exact dominated area for 2D minimization against reference point (ref1, ref2)."""
    if points.size == 0:
        return 0.0
    ref1, ref2 = ref_point
    pts = np.asarray(points, dtype=np.float64)
    valid = pts[(pts[:, 0] < ref1) & (pts[:, 1] < ref2)]
    if valid.size == 0:
        return 0.0

    nd = pareto_front_2d_min(valid)
    area = 0.0
    prev_f2 = ref2
    for f1, f2 in nd:
        width = max(0.0, ref1 - float(f1))
        height = max(0.0, prev_f2 - float(f2))
        area += width * height
        prev_f2 = float(f2)
    return float(area)


def resolve_run_log_path(raw_dir: Path, variant: str, seed: int) -> Path | None:
    """Locate a seed log under <raw_dir>/<variant>/seed_<NN>.jsonl (or flat fallback)."""
    candidates = [
        raw_dir / variant / f"seed_{seed:02d}.jsonl",
        raw_dir / variant / f"seed_{seed}.jsonl",
        raw_dir / f"{variant}_seed_{seed:02d}.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def parse_run_jsonl(path: Path) -> dict[str, Any]:
    """Parse header (first line), generation records, and final record (last line) read-only."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return {"header": {}, "generations": [], "final": {}, "path": str(path)}

    header: dict[str, Any] = {}
    generations: list[dict[str, Any]] = []
    final: dict[str, Any] = {}

    for idx, rec in enumerate(records):
        rec_type = rec.get("type")
        if rec_type == "header" or (
            idx == 0 and ("initial_population_hash" in rec or "initial_population" in rec or "seed" in rec)
        ):
            header = rec
        elif rec_type == "final" or (
            idx == len(records) - 1
            and "generation" not in rec
            and ("stopped_by" in rec or "achieved_unique" in rec or "total_proposals" in rec)
        ):
            final = rec
        elif rec_type == "generation" or "generation" in rec:
            generations.append(rec)

    generations.sort(key=lambda r: int(r.get("generation", 0)))
    return {
        "header": header,
        "generations": generations,
        "final": final,
        "path": str(path),
    }


def compute_summary_stats(
    values: list[float] | np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> SummaryStats:
    """Compute median, IQR, and 95% bootstrap confidence interval via resampling with replacement."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)
    if n == 0:
        return SummaryStats(0, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan)

    q1, median, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    iqr = float(q3 - q1)

    rng = np.random.default_rng(seed)
    boot_medians = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_medians[i] = float(np.median(sample))

    ci_low, ci_high = np.percentile(boot_medians, [2.5, 97.5])
    return SummaryStats(
        n=n,
        median=float(median),
        q1=float(q1),
        q3=float(q3),
        iqr=iqr,
        ci95_low=float(ci_low),
        ci95_high=float(ci_high),
    )


def verify_matched_initial_populations(
    runs_a: dict[int, dict[str, Any]],
    runs_b: dict[int, dict[str, Any]],
    seeds: list[int],
) -> tuple[list[int], list[str]]:
    """Return seeds whose initial populations are verified identical across two groups."""
    verified_seeds: list[int] = []
    mismatches: list[str] = []

    for s in seeds:
        if s not in runs_a or s not in runs_b:
            mismatches.append(f"seed {s}: missing run in one group")
            continue
        ha = runs_a[s].get("header", {}).get("initial_population_hash")
        hb = runs_b[s].get("header", {}).get("initial_population_hash")
        pa = runs_a[s].get("header", {}).get("initial_population")
        pb = runs_b[s].get("header", {}).get("initial_population")

        if ha is not None and hb is not None:
            if ha == hb:
                verified_seeds.append(s)
            else:
                mismatches.append(f"seed {s}: hash mismatch")
        elif pa is not None and pb is not None:
            if sorted(pa) == sorted(pb):
                verified_seeds.append(s)
            else:
                mismatches.append(f"seed {s}: initial_population mismatch")
        else:
            mismatches.append(f"seed {s}: missing initial_population_hash")

    return verified_seeds, mismatches


def compare_two_groups(
    values_a: dict[int, float],
    values_b: dict[int, float],
    runs_a: dict[int, dict[str, Any]] | None = None,
    runs_b: dict[int, dict[str, Any]] | None = None,
    force_unpaired: bool = False,
) -> ComparisonTestResult:
    """Run Wilcoxon signed-rank if matched initial populations hold; else Mann-Whitney U."""
    common_seeds = sorted(set(values_a).intersection(values_b))
    arr_a = np.asarray([values_a[s] for s in common_seeds], dtype=np.float64)
    arr_b = np.asarray([values_b[s] for s in common_seeds], dtype=np.float64)

    if not force_unpaired and runs_a is not None and runs_b is not None:
        verified, mismatches = verify_matched_initial_populations(runs_a, runs_b, common_seeds)
        if len(verified) == len(common_seeds) and len(common_seeds) > 0:
            diffs = arr_a - arr_b
            if np.allclose(diffs, 0.0):
                return ComparisonTestResult(
                    test_name="wilcoxon_signed_rank",
                    statistic=0.0,
                    p_value=1.0,
                    paired_seeds_verified=len(verified),
                    total_seeds_compared=len(common_seeds),
                    alternative="two-sided",
                    zero_method="wilcox",
                    p_value_method="auto",
                    note="All paired differences are zero.",
                )
            stat, p_val = stats.wilcoxon(arr_a, arr_b, alternative="two-sided", zero_method="wilcox")
            return ComparisonTestResult(
                test_name="wilcoxon_signed_rank",
                statistic=float(stat),
                p_value=float(p_val),
                paired_seeds_verified=len(verified),
                total_seeds_compared=len(common_seeds),
                alternative="two-sided",
                zero_method="wilcox",
                p_value_method="auto",
                note="Matched initial populations verified across all seeds.",
            )

        reason = "; ".join(mismatches[:3]) if mismatches else "no matched seeds verified"
        all_a = np.asarray(list(values_a.values()), dtype=np.float64)
        all_b = np.asarray(list(values_b.values()), dtype=np.float64)
        stat, p_val = stats.mannwhitneyu(all_a, all_b, alternative="two-sided")
        return ComparisonTestResult(
            test_name="mann_whitney_u",
            statistic=float(stat),
            p_value=float(p_val),
            paired_seeds_verified=len(verified),
            total_seeds_compared=len(common_seeds),
            alternative="two-sided",
            zero_method=None,
            p_value_method="asymptotic_or_exact_auto",
            note=f"Fell back to Mann-Whitney U ({reason}).",
        )

    all_a = np.asarray(list(values_a.values()), dtype=np.float64)
    all_b = np.asarray(list(values_b.values()), dtype=np.float64)
    stat, p_val = stats.mannwhitneyu(all_a, all_b, alternative="two-sided")
    return ComparisonTestResult(
        test_name="mann_whitney_u",
        statistic=float(stat),
        p_value=float(p_val),
        paired_seeds_verified=0,
        total_seeds_compared=len(common_seeds),
        alternative="two-sided",
        zero_method=None,
        p_value_method="asymptotic_or_exact_auto",
        note="Independent / unpaired comparison.",
    )


def _build_paired_comparison(
    name_a: str,
    name_b: str,
    final_hv_by_variant: dict[str, dict[int, float]],
    parsed_by_variant: dict[str, dict[int, dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]]]:
    """Build comparison test, win/loss/tie counts, and paired seed rows for two variants."""
    vals_a = final_hv_by_variant.get(name_a, {})
    vals_b = final_hv_by_variant.get(name_b, {})
    test_res = compare_two_groups(
        values_a=vals_a,
        values_b=vals_b,
        runs_a=parsed_by_variant.get(name_a),
        runs_b=parsed_by_variant.get(name_b),
        force_unpaired=False,
    )
    common_seeds = sorted(set(vals_a).intersection(vals_b))
    paired_rows = [
        {
            "seed": s,
            name_a: vals_a[s],
            name_b: vals_b[s],
            "diff": vals_a[s] - vals_b[s],
        }
        for s in common_seeds
    ]
    wlt = {
        f"{name_a}_wins": sum(1 for r in paired_rows if r["diff"] > 0.0),
        f"{name_b}_wins": sum(1 for r in paired_rows if r["diff"] < 0.0),
        "ties": sum(1 for r in paired_rows if r["diff"] == 0.0),
    }
    return asdict(test_res), wlt, paired_rows


def analyze(
    raw_dir: Path,
    out_dir: Path,
    bench_pth: Path | None = None,
    precomputed_csv: Path | None = None,
    baseline_csv: Path | None = None,
    variants: tuple[str, ...] | list[str] = DEFAULT_VARIANTS,
    seeds: list[int] | None = None,
    n_bootstrap: int = 10000,
) -> dict[str, Any]:
    """Run hypervolume, trajectory, summary, and hypothesis test analysis."""
    if seeds is None:
        seeds = list(range(30))
    active_variants = tuple(variants)

    if precomputed_csv is not None:
        df_bench = pd.read_csv(precomputed_csv)
        raw_err = np.asarray([_to_error_fraction(v) for v in df_bench["val_error"]], dtype=np.float64)
        raw_flops = df_bench["flops"].to_numpy(dtype=np.float64)
    elif bench_pth is not None:
        raw_err, raw_flops = load_nasbench201_table(bench_pth)
    else:
        raise ValueError("Provide either --bench-pth or --precomputed-csv.")

    err_min, err_max = float(np.min(raw_err)), float(np.max(raw_err))
    flops_min, flops_max = float(np.min(raw_flops)), float(np.max(raw_flops))

    norm_err_all, norm_flops_all = normalize_objectives(
        raw_err, raw_flops, err_min, err_max, flops_min, flops_max
    )
    hv_exact = hypervolume_2d_min(
        np.column_stack([norm_err_all, norm_flops_all]), ref_point=REF_POINT
    )
    if hv_exact <= 0.0:
        raise RuntimeError("Computed HV_exact <= 0; check reference point and normalized bounds.")

    parsed_by_variant: dict[str, dict[int, dict[str, Any]]] = {v: {} for v in active_variants}
    trajectory_rows: list[dict[str, Any]] = []
    final_hv_by_variant: dict[str, dict[int, float]] = {v: {} for v in active_variants}
    final_summary_rows: list[dict[str, Any]] = []

    for variant in active_variants:
        for seed in seeds:
            jsonl_path = resolve_run_log_path(raw_dir, variant, seed)
            if jsonl_path is None:
                continue
            run_data = parse_run_jsonl(jsonl_path)
            parsed_by_variant[variant][seed] = run_data

            last_frac = math.nan
            for gen_rec in run_data["generations"]:
                gen_idx = int(gen_rec.get("generation", 0))
                front_f = gen_rec.get("front_F", [])
                if front_f:
                    pts = np.asarray(front_f, dtype=np.float64)
                    f1_arr = np.asarray([_to_error_fraction(x) for x in pts[:, 0]], dtype=np.float64)
                    f2_arr = pts[:, 1].astype(np.float64)
                    n_e, n_fl = normalize_objectives(
                        f1_arr, f2_arr, err_min, err_max, flops_min, flops_max
                    )
                    hv_run = hypervolume_2d_min(
                        np.column_stack([n_e, n_fl]), ref_point=REF_POINT
                    )
                else:
                    hv_run = 0.0

                hv_frac = hv_run / hv_exact
                last_frac = hv_frac
                trajectory_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "generation": gen_idx,
                        "n_unique": int(gen_rec.get("n_unique", 0)),
                        "n_proposals": int(gen_rec.get("n_proposals", 0)),
                        "hv_run": hv_run,
                        "hv_exact": hv_exact,
                        "hv_fraction": hv_frac,
                    }
                )

            if not math.isnan(last_frac):
                final_hv_by_variant[variant][seed] = last_frac
                final_summary_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "final_hv_fraction": last_frac,
                        "stopped_by": run_data.get("final", {}).get("stopped_by", ""),
                        "achieved_unique": run_data.get("final", {}).get("achieved_unique", ""),
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    traj_df = pd.DataFrame(trajectory_rows)
    final_df = pd.DataFrame(final_summary_rows)
    traj_df.to_csv(out_dir / "hv_trajectories.csv", index=False)
    final_df.to_csv(out_dir / "final_hv_fractions.csv", index=False)

    gen_stats_rows: list[dict[str, Any]] = []
    if not traj_df.empty:
        for (variant, gen_idx), grp in traj_df.groupby(["variant", "generation"]):
            st = compute_summary_stats(
                grp["hv_fraction"].to_numpy(dtype=np.float64),
                n_bootstrap=n_bootstrap,
                seed=100 + int(gen_idx),
            )
            gen_stats_rows.append(
                {"variant": variant, "generation": int(gen_idx), **asdict(st)}
            )
    pd.DataFrame(gen_stats_rows).to_csv(out_dir / "generation_hv_summary.csv", index=False)

    variant_seeds = {v: 200 + idx for idx, v in enumerate(active_variants)}
    variant_summaries = {
        v: asdict(
            compute_summary_stats(
                list(final_hv_by_variant[v].values()),
                n_bootstrap=n_bootstrap,
                seed=variant_seeds[v],
            )
        )
        for v in active_variants
    }

    report: dict[str, Any] = {
        "variants": list(active_variants),
        "reference_point": list(REF_POINT),
        "normalization_bounds": {
            "val_error_min": err_min,
            "val_error_max": err_max,
            "flops_min": flops_min,
            "flops_max": flops_max,
        },
        "hv_exact": hv_exact,
        "bootstrap_config": {
            "n_resamples": n_bootstrap,
            "ci_level": 0.95,
            "method": "percentile",
            "statistic": "median",
            "variant_rng_seeds": variant_seeds,
        },
        "final_hv_fraction_summary": variant_summaries,
    }

    if {"main", "mutation_off"}.issubset(set(active_variants)):
        ab_test, ab_wlt, ab_rows = _build_paired_comparison(
            "main", "mutation_off", final_hv_by_variant, parsed_by_variant
        )
        report["win_loss_tie"] = ab_wlt
        report["main_vs_mutation_off_test"] = ab_test
        report["paired_seed_results"] = ab_rows

    if {"V1", "V0"}.issubset(set(active_variants)):
        p2_test, p2_wlt, p2_rows = _build_paired_comparison(
            "V1", "V0", final_hv_by_variant, parsed_by_variant
        )
        report["p2_win_loss_tie"] = p2_wlt
        report["v1_vs_v0_test"] = p2_test
        report["paired_seed_results_v1_vs_v0"] = p2_rows

    baseline_comparisons: dict[str, Any] = {}
    primary_ref = "main" if "main" in active_variants else active_variants[0]
    if baseline_csv is not None and baseline_csv.exists():
        df_base = pd.read_csv(baseline_csv)
        if "hv_fraction" in df_base.columns:
            base_vals = {
                idx: float(val) for idx, val in enumerate(df_base["hv_fraction"].dropna())
            }
        elif {"val_error", "flops"}.issubset(df_base.columns):
            b_err = np.asarray([_to_error_fraction(v) for v in df_base["val_error"]], dtype=np.float64)
            b_fl = df_base["flops"].to_numpy(dtype=np.float64)
            n_be, n_bfl = normalize_objectives(b_err, b_fl, err_min, err_max, flops_min, flops_max)
            b_hv = hypervolume_2d_min(np.column_stack([n_be, n_bfl]), ref_point=REF_POINT)
            base_vals = {0: b_hv / hv_exact}
        else:
            base_vals = {}

        if base_vals and final_hv_by_variant.get(primary_ref):
            baseline_comparisons[f"{primary_ref}_vs_baseline"] = asdict(
                compare_two_groups(
                    values_a=final_hv_by_variant[primary_ref],
                    values_b=base_vals,
                    force_unpaired=True,
                )
            )

    report["baseline_comparisons"] = baseline_comparisons

    (out_dir / "analysis_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute normalized hypervolume fractions, summary stats, and hypothesis tests."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/processed"))
    parser.add_argument(
        "--bench-pth",
        type=Path,
        default=Path("data/NAS-Bench-201-v1_1-096897.pth"),
    )
    parser.add_argument(
        "--precomputed-csv",
        type=Path,
        default=None,
        help="Optional CSV with columns val_error,flops across all 15,625 entries.",
    )
    parser.add_argument(
        "--baseline-csv",
        type=Path,
        default=None,
        help="Optional CSV with baseline hv_fraction or val_error,flops for Mann-Whitney U.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        help="Variant subdirectories under --raw-dir to analyze (default: main mutation_off).",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()

    report = analyze(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        bench_pth=args.bench_pth,
        precomputed_csv=args.precomputed_csv,
        baseline_csv=args.baseline_csv,
        variants=args.variants,
        n_bootstrap=args.bootstrap_samples,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()