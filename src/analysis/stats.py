"""T16: statistics and Win/Tie/Loss tables.

Reads the per-seed HV / IGD scores from results/processed/metrics.csv and
produces:
- mean +/- std and median (IQR) for every method, dataset and budget
- two-sided paired Wilcoxon signed-rank tests (seed i against seed i)
- Holm-corrected p-values (one Holm group per result table)
- Win / Tie / Loss (+ / = / -) labels and summary counts

Rules (from the Phase 2 plan):
- Seeds 0-29 are the same for every method, so the test is paired.
- Main test: HV at 1,000 queries, 3 datasets x 4 baselines = 12 tests.
- A win or a loss needs a Holm-corrected p below 0.05 AND a better mean.
    Everything else is a tie.
- HV: higher is better.  IGD: lower is better.

Run:
    python -m analysis.stats --scores results/processed/metrics.csv \
        --tiers results/processed/tier_test_accuracy.json --out results/tables

Also built when a tier file is given: test accuracy per FLOPs tier
(mean ± std, empty tiers counted) and paired tests against the baselines.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from src.analysis.paired_stats import holm_correct, paired_effects, paired_wilcoxon

# --------------------------------------------------------------------------
# Settings fixed by the plan
# --------------------------------------------------------------------------

COLUMNS = ["dataset", "method", "seed", "budget", "hv", "igd"]
REQUIRED_METRICS_COLUMNS = {"dataset", "method", "seed", "checkpoint", "hv_frac", "igd"}

DATASETS = ["cifar10-valid", "cifar100", "ImageNet16-120"]
DATASET_ALIASES = {"cifar10": "cifar10-valid"}

REFERENCE = "NSGA-II-Repair"
BASELINES = ["RS", "REA", "MOEA/D", "ZC-Rank"]
ABLATIONS = [
    "NSGA-II-NoRepair",
    "NSGA-II-MutationOff",
    "NSGA-II-CrossoverOff",
    "NSGA-II-CacheOff",
]
# NSGA-II-Diversity runs on CIFAR-10 only, so it is not required everywhere.
OPTIONAL_METHODS = ["NSGA-II-Diversity"]

METHOD_ALIASES = {
    "nsga2_repair": "NSGA-II-Repair",
    "random_search": "RS",
    "rea": "REA",
    "moead": "MOEA/D",
    "zc_rank": "ZC-Rank",
    "nsga2_no_repair": "NSGA-II-NoRepair",
    "nsga2_mutation_off": "NSGA-II-MutationOff",
    "nsga2_crossover_off": "NSGA-II-CrossoverOff",
    "nsga2_cache_off": "NSGA-II-CacheOff",
    "nsga2_diversity": "NSGA-II-Diversity",
}

PHASE3_BASELINES = ["HashOff", "RS", "REA", "MOEA/D", "ZC-Rank",
                    "NSGA-II-Repair", "Full+MOACO", "Full+MOPSO"]
PHASE3_ABLATIONS = ["NSGA-II-NoRepair", "NSGA-II-MutationOff",
                    "NSGA-II-CrossoverOff", "NSGA-II-CacheOff",
                    "NSGA-II-Diversity", "MAEOff", "RandInject"]
PHASE3_METHODS = {"Full", *PHASE3_BASELINES, *PHASE3_ABLATIONS,
                  "MOACO", "MOPSO", "Full+CDP", "HashOff+CDP",
                  "Full+MOACO+CDP", "Full+MOPSO+CDP"}
PHASE3_ALIASES = {**METHOD_ALIASES, **{m: m for m in PHASE3_METHODS},
                  "full": "Full", "hash_off": "HashOff", "full_moaco": "Full+MOACO",
                  "full_mopso": "Full+MOPSO", "mae_off": "MAEOff",
                  "randinject": "RandInject"}

BUDGETS = [500, 1000]

# Verified run logs: 840 runs (28 configs x 30 seeds 0-29) on commit
# 4365f40585d050aba97e61eb61e2f9c7cae6fa8a; 77 mutation_off safeguard
# stops and cache_off max_calls=1000 are expected; n_repaired=9256,
# n_repair_failed=0 (60 .jsonl per folder = 30 run logs + 30 .evals.jsonl).
# Reproducibility note: WARNING: uncommitted changes logged in run header.
SEEDS = list(range(30))

ALPHA = 0.05

BOOTSTRAP_N = 10_000
BOOTSTRAP_LEVEL = 0.95
BOOTSTRAP_SEED = 0   # fixed so the tables are reproducible

# metric name -> True if a higher value is better
METRICS = {"hv": True, "igd": False}

NOTES = {
    "NSGA-II-CacheOff": "equal benchmark calls, not equal unique architectures",
}

# ---- Test accuracy per FLOPs tier ----------------------------------------
TIER_COLUMNS = ["dataset", "method", "seed", "budget", "tier", "test_acc"]
TIERS = [1, 2, 3, 4]
TIER_METHODS = [REFERENCE, *BASELINES]

# ---- Default input / output paths ----------------------------------------
DEFAULT_SCORES_PATH = "results/processed/metrics.csv"
DEFAULT_TIERS_PATH = "results/processed/tier_test_accuracy.json"
DEFAULT_OUT_DIR = "results/tables"


# --------------------------------------------------------------------------
# Loading and checking the data
# --------------------------------------------------------------------------

def load_scores(path: str | Path, *, phase3=False) -> pd.DataFrame:
    """Read metrics.csv and normalize to COLUMNS."""
    df = pd.read_csv(path)

    missing = sorted(REQUIRED_METRICS_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"metrics file is missing columns: {missing}")

    df = df.copy()
    if "reached" not in df:
        warnings.warn("Legacy scores lack reached; budget completion is unverified", stacklevel=2)
        df["reached"] = not phase3
        df["completion_verified"] = False
    else:
        values = df["reached"].astype(str).str.strip().str.lower()
        if not values.isin(["true", "false", "1", "0"]).all():
            raise ValueError("reached must contain boolean values")
        df["reached"] = values.isin(["true", "1"])
        df["completion_verified"] = True
    df["method_norm"] = (
        df["method"].astype(str).str.strip().replace(METHOD_ALIASES)
    )
    if phase3:
        df["method_norm"] = df["method"].astype(str).str.strip().replace(PHASE3_ALIASES)
    if "count" in df.columns:
        count_col = df["count"].astype(str).str.strip()
        checkpoint_num = pd.to_numeric(df["checkpoint"], errors="coerce")
        is_cache_off_budget = (
            (df["method_norm"] == "NSGA-II-CacheOff")
            & (checkpoint_num.isin(BUDGETS))
            & (count_col.isin({"calls", "benchmark calls"}))
        )
        df = df[(count_col == "unique") | is_cache_off_budget].copy()

    df = df.rename(columns={"checkpoint": "budget", "hv_frac": "hv"})
    df["method"] = df["method_norm"]
    extra = [c for c in ("reached", "completion_verified", "scope", "latency_level",
                         "feasible_hv_frac") if c in df]
    df = df[COLUMNS + extra].copy()

    for col in ("dataset", "method"):
        df[col] = df[col].astype(str).str.strip()
    df["dataset"] = df["dataset"].replace(DATASET_ALIASES)
    df["seed"] = df["seed"].astype(int)
    df["budget"] = df["budget"].astype(int)
    df = df[df["budget"].isin(BUDGETS)].copy()
    # df["budget"] = df["budget"].astype(int)
    for col in METRICS:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not phase3 and df.loc[df["reached"], col].isna().any():
            raise ValueError(f"column '{col}' contains missing values")

    known_methods = ({*PHASE3_METHODS} if phase3 else
                     {REFERENCE, *BASELINES, *ABLATIONS, *OPTIONAL_METHODS})
    bad_ds = sorted(set(df["dataset"]) - set(DATASETS))
    bad_me = sorted(set(df["method"]) - known_methods)
    bad_bu = sorted(set(df["budget"]) - set(BUDGETS))
    if bad_ds or bad_me or bad_bu:
        raise ValueError(
            "unknown labels in metrics file -> "
            f"datasets: {bad_ds}, methods: {bad_me}, budgets: {bad_bu}"
        )
    return df


def check_complete(
    df: pd.DataFrame,
    datasets=DATASETS,
    methods=None,
    budgets=BUDGETS,
    seeds=SEEDS,
) -> None:
    """Stop with an error unless every method has every seed exactly once.

    A paired test is wrong if seeds are missing or repeated, so this fails
    loudly instead of continuing.
    """
    if methods is None:
        methods = [REFERENCE, *BASELINES, *ABLATIONS]
    if "reached" in df:
        df = df[df.reached]
    expected = list(seeds)
    problems = []
    for ds in datasets:
        for me in methods:
            for bu in budgets:
                sub = df[(df.dataset == ds) & (df.method == me) & (df.budget == bu)]
                got = sorted(sub["seed"].tolist())
                if got != expected:
                    dup = sorted({s for s in got if got.count(s) > 1})
                    miss = sorted(set(expected) - set(got))
                    extra = sorted(set(got) - set(expected))
                    problems.append(
                        f"{ds} / {me} / budget {bu}: missing seeds {miss}, "
                        f"duplicated seeds {dup}, unexpected seeds {extra}"
                    )
    if problems:
        shown = "\n  ".join(problems[:10])
        more = f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise ValueError(f"seed check failed:\n  {shown}{more}")


def _values(df, dataset, method, budget, metric, seeds=SEEDS) -> np.ndarray:
    """Scores for one method, ordered by seed (this is what pairs the runs)."""
    sub = df[(df.dataset == dataset) & (df.method == method) & (df.budget == budget)]
    if "reached" in sub:
        sub = sub[sub.reached]
    if sub["seed"].duplicated().any():
        raise ValueError(f"duplicate seeds for {dataset} / {method} / {budget}")
    series = sub.set_index("seed")[metric].reindex(list(seeds))
    if series.isna().any():
        raise ValueError(
            f"missing seeds for {dataset} / {method} / {budget}: "
            f"{[s for s, v in series.items() if pd.isna(v)]}"
        )
    return series.to_numpy(dtype=float)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def outcome(p_holm: float, ref_mean: float, opp_mean: float,
            higher_is_better: bool, alpha: float = ALPHA) -> str:
    """'+' win, '-' loss, '=' tie for the reference method.

    Win or loss needs Holm p < alpha AND a better mean. Otherwise tie.
    """
    if not p_holm < alpha or ref_mean == opp_mean:
        return "="
    ref_better = ref_mean > opp_mean if higher_is_better else ref_mean < opp_mean
    return "+" if ref_better else "-"


def mean_std_text(x, digits: int = 4) -> str:
    """'mean ± std' (sample std, ddof=1) for any 1-D array of values."""
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}"


def bootstrap_ci(x, n_boot: int = BOOTSTRAP_N, level: float = BOOTSTRAP_LEVEL,
                 seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of x."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def summary_table(df, metric, methods=None, datasets=DATASETS,
                  budgets=BUDGETS, seeds=SEEDS) -> pd.DataFrame:
    """Mean ± std and median (IQR) per dataset, budget and method."""
    if methods is None:
        methods = [REFERENCE, *BASELINES, *ABLATIONS]
    rows = []
    for ds in datasets:
        for bu in budgets:
            for me in methods:
                x = _values(df, ds, me, bu, metric, seeds)
                q1, med, q3 = np.percentile(x, [25, 50, 75])
                ci_lo, ci_hi = bootstrap_ci(x)
                rows.append({
                    "metric": metric, "dataset": ds, "budget": bu, "method": me,
                    "n": len(x), "mean": x.mean(), "std": x.std(ddof=1),
                    "mean_ci_low": ci_lo, "mean_ci_high": ci_hi,
                    "median": med, "q1": q1, "q3": q3, "iqr": q3 - q1,
                    "mean_pm_std": mean_std_text(x),
                    "median_iqr": f"{med:.4f} ({q1:.4f}-{q3:.4f})",
                })
    return pd.DataFrame(rows)


def compare_table(df, metric, budget, opponents, reference=REFERENCE,
                  datasets=DATASETS, seeds=SEEDS, alpha=ALPHA) -> pd.DataFrame:
    """One result table: reference vs each opponent on each dataset.

    All tests in this table form ONE Holm group.
    """
    higher = METRICS[metric]
    rows = []
    for ds in datasets:
        for opp in opponents:
            def series(method):
                sub = df[(df.dataset == ds) & (df.method == method) & (df.budget == budget)]
                if sub.seed.duplicated().any():
                    raise ValueError(f"duplicate seeds for {ds} / {method} / {budget}")
                if "reached" in sub:
                    sub = sub[sub.reached]
                return sub.set_index("seed")[metric].reindex(list(seeds))

            a, b = series(reference), series(opp)
            valid = np.isfinite(a.to_numpy(dtype=float)) & np.isfinite(b.to_numpy(dtype=float))
            missing = [int(s) for s, ok in zip(seeds, valid) if not ok]
            ref, other = a.to_numpy(dtype=float)[valid], b.to_numpy(dtype=float)[valid]
            if len(ref):
                stat, p = paired_wilcoxon(ref, other)
                d_lo, d_hi = bootstrap_ci(ref - other)
                n_nonzero, median_diff, rank_biserial = paired_effects(ref, other)
            else:
                stat = p = d_lo = d_hi = median_diff = rank_biserial = np.nan
                n_nonzero = 0

            def quartiles(x):
                return np.percentile(x, [25, 50, 75]) if len(x) else [np.nan] * 3

            aq1, am, aq3 = quartiles(ref)
            bq1, bm, bq3 = quartiles(other)
            rows.append({
                "metric": metric, "budget": budget, "dataset": ds,
                "reference": reference, "opponent": opp, "n_seeds": len(ref),
                "n_nonzero": n_nonzero, "missing_seeds": ",".join(map(str, missing)),
                "complete_pairs": not missing,
                "median_diff": median_diff, "rank_biserial": rank_biserial,
                "ref_q1": aq1, "ref_median": am, "ref_q3": aq3,
                "opp_q1": bq1, "opp_median": bm, "opp_q3": bq3,
                "ref_mean": ref.mean() if len(ref) else np.nan,
                "ref_std": ref.std(ddof=1) if len(ref) > 1 else np.nan,
                "opp_mean": other.mean() if len(other) else np.nan,
                "opp_std": other.std(ddof=1) if len(other) > 1 else np.nan,
                "ref_mean_pm_std": mean_std_text(ref) if len(ref) > 1 else "NR",
                "opp_mean_pm_std": mean_std_text(other) if len(other) > 1 else "NR",
                "diff_mean": float((ref - other).mean()) if len(ref) else np.nan,
                "diff_ci_low": d_lo, "diff_ci_high": d_hi,
                "statistic": stat, "p_raw": p,
                "note": NOTES.get(opp, ""),
            })
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_correct(table["p_raw"].where(table.complete_pairs, 1.0).fillna(1.0).to_numpy())
    table.loc[~table.complete_pairs | table["p_raw"].isna(), "p_holm"] = np.nan
    table["outcome"] = [
        "NR" if not r.complete_pairs else outcome(r.p_holm, r.ref_mean, r.opp_mean, higher, alpha)
        for r in table.itertuples()
    ]
    return table


def main_table(df, seeds=SEEDS) -> pd.DataFrame:
    """The main test: HV at 1,000 queries, 3 datasets x 4 baselines = 12."""
    table = compare_table(df, "hv", 1000, BASELINES, seeds=seeds)
    if len(table) != 12:
        raise AssertionError(f"main test must have 12 tests, got {len(table)}")
    return table


def phase3_family_tables(df, metric="hv", *, include_constrained=False,
                         include_optional=False, seeds=SEEDS) -> dict[str, pd.DataFrame]:
    """Build separate Holm families from normalized Phase 3 score rows.

    Constrained rows require scope=K1, latency_level and feasible_hv_frac.
    Optional rows require scope=O1. Phase 2 tables are not inputs to these families.
    """
    if metric not in METRICS:
        raise ValueError("metric must be hv or igd")
    def scoped(scope):
        return df[df.scope == scope] if "scope" in df else df

    def family(parts):
        table = pd.concat(parts, ignore_index=True)
        table["p_holm"] = holm_correct(table.p_raw.where(table.complete_pairs, 1.0).fillna(1.0).to_numpy())
        table.loc[~table.complete_pairs | table.p_raw.isna(), "p_holm"] = np.nan
        table["outcome"] = [
            "NR" if not r.complete_pairs else outcome(
                r.p_holm, r.ref_mean, r.opp_mean, METRICS[metric])
            for r in table.itertuples()
        ]
        return table

    def compare(data, budget, ref, opponents, datasets):
        return compare_table(data, metric, budget, opponents, reference=ref,
                             datasets=datasets, seeds=seeds)

    tables = {}
    u1, u2 = scoped("U1"), scoped("U2")
    if "scope" in df:
        u2 = pd.concat([u2, u1[u1.method == "Full"]], ignore_index=True)
    s4 = scoped("S4") if "scope" in df and (df.scope == "S4").any() else pd.concat(
        [u1[u1.method.isin(["Full+MOACO", "Full+MOPSO"])],
         scoped("U2")[scoped("U2").method == "RandInject"]], ignore_index=True
    ) if "scope" in df else df
    for name, budget in (("S1", 500), ("S2", 1000)):
        tables[name] = family([compare(u1, budget, "Full", PHASE3_BASELINES, ["cifar10-valid"])])
    tables["S3"] = family([compare(u2, 1000, "Full", PHASE3_ABLATIONS, ["cifar10-valid"])])
    tables["S4"] = family([
        compare(s4, 1000, ref, [opp], ["cifar10-valid"])
        for ref, opp in (("Full+MOACO", "Full+MOPSO"), ("Full+MOACO", "RandInject"),
                         ("Full+MOPSO", "RandInject"))
    ])
    if include_constrained:
        if metric != "hv":
            raise ValueError("K1 secondary metrics are descriptive only")
        required = {"scope", "latency_level", "feasible_hv_frac"}
        if not required.issubset(df.columns):
            raise ValueError(f"K1 requires columns {sorted(required - set(df.columns))}")
        # The nine unconstrained configurations are Full and the eight other U1 methods.
        opponents = ["HashOff+CDP", "Full+MOACO+CDP", "Full+MOPSO+CDP",
                     "Full", *PHASE3_BASELINES]
        for name, budget, level in (("S5", 500, 1), ("S6", 1000, 1),
                                    ("S7", 500, 2), ("S8", 1000, 2)):
            sub = scoped("K1")
            sub = sub[sub.latency_level == level].copy()
            sub["hv"] = pd.to_numeric(sub["feasible_hv_frac"], errors="raise")
            tables[name] = family([compare(sub, budget, "Full+CDP", opponents, ["cifar10-valid"])])
    if include_optional:
        if "scope" not in df:
            raise ValueError("O1 requires a scope column")
        for name, ds, budget in (("S9", "cifar100", 500), ("S10", "cifar100", 1000),
                                 ("S11", "ImageNet16-120", 500), ("S12", "ImageNet16-120", 1000)):
            tables[name] = family([compare(scoped("O1"), budget, "Full",
                                          ["HashOff", "Full+MOACO", "Full+MOPSO"], [ds])])
    return tables


def win_tie_loss_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Count wins, ties and losses per opponent across datasets."""
    rows = []
    for (metric, budget, opp), g in table.groupby(
            ["metric", "budget", "opponent"], sort=False):
        w = int((g.outcome == "+").sum())
        t = int((g.outcome == "=").sum())
        l = int((g.outcome == "-").sum())
        rows.append({"metric": metric, "budget": budget, "opponent": opp,
                     "wins": w, "ties": t, "losses": l,
                     "w_t_l": f"{w}/{t}/{l}"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Test accuracy per FLOPs tier
# --------------------------------------------------------------------------

def load_tiers(path: str | Path) -> pd.DataFrame:
    """Read the tier test-accuracy CSV. A blank test_acc means an empty tier."""
    df = pd.read_csv(path)
    missing = [c for c in TIER_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"tier file is missing columns: {missing}")
    df = df[TIER_COLUMNS].copy()
    for col in ("dataset", "method"):
        df[col] = df[col].astype(str).str.strip()
    df["dataset"] = df["dataset"].replace(DATASET_ALIASES)
    df["method"] = df["method"].replace(METHOD_ALIASES)
    for col in ("seed", "budget", "tier"):
        df[col] = df[col].astype(int)
    df["test_acc"] = pd.to_numeric(df["test_acc"], errors="raise")  # blank -> NaN

    known = {REFERENCE, *BASELINES, *ABLATIONS, *OPTIONAL_METHODS}
    bad_ds = sorted(set(df["dataset"]) - set(DATASETS))
    bad_me = sorted(set(df["method"]) - known)
    bad_bu = sorted(set(df["budget"]) - set(BUDGETS))
    bad_ti = sorted(set(df["tier"]) - set(TIERS))
    if bad_ds or bad_me or bad_bu or bad_ti:
        raise ValueError(
            "unknown labels in tier file -> "
            f"datasets: {bad_ds}, methods: {bad_me}, budgets: {bad_bu}, "
            f"tiers: {bad_ti}"
        )
    return df


def load_tiers_json(path: str | Path, budget: int = 1000) -> pd.DataFrame:
    """Read the tier test-accuracy JSON written by analysis/test_accuracy.py.

    Each result has dataset, method, seed, tier, status, and test_accuracy.
    status "no_candidate" is an empty tier (NaN test_acc). An
    "unavailable_benchmark_record" stops the run.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "results" not in payload:
        raise ValueError("tier JSON has no 'results' list")
    rows = []
    for r in payload["results"]:
        status = r.get("status")
        if status == "unavailable_benchmark_record":
            raise ValueError(
                f"benchmark record unavailable for {r.get('dataset')} / "
                f"{r.get('method')} / seed {r.get('seed')} / tier {r.get('tier')}: "
                f"{r.get('error')}")
        if status not in ("evaluated", "no_candidate"):
            raise ValueError(f"unexpected status {status!r}")
        try:
            tier = int(r["tier"])
        except (TypeError, ValueError):
            raise ValueError(f"tier must be a number 1-4, got {r['tier']!r}") from None
        acc = r.get("test_accuracy")
        rows.append({
            "dataset": str(r["dataset"]).strip(),
            "method": str(r["method"]).strip(),
            "seed": int(r["seed"]),
            "budget": int(r.get("budget", budget)),
            "tier": tier,
            "test_acc": np.nan if status == "no_candidate" else acc,
        })
    df = pd.DataFrame(rows, columns=TIER_COLUMNS)
    df["dataset"] = df["dataset"].replace(DATASET_ALIASES)
    df["method"] = df["method"].replace(METHOD_ALIASES)
    df["test_acc"] = pd.to_numeric(df["test_acc"], errors="raise")
    known = {REFERENCE, *BASELINES, *ABLATIONS, *OPTIONAL_METHODS}
    bad = (
        sorted(set(df.dataset) - set(DATASETS)),
        sorted(set(df.method) - known),
        sorted(set(df.budget) - set(BUDGETS)),
        sorted(set(df.tier) - set(TIERS)),
    )
    if any(bad):
        raise ValueError(
            "unknown labels in tier JSON -> "
            f"datasets: {bad[0]}, methods: {bad[1]}, budgets: {bad[2]}, tiers: {bad[3]}"
        )
    return df


def check_tiers_complete(df, datasets=DATASETS, methods=TIER_METHODS,
                         budgets=BUDGETS, tiers=TIERS, seeds=SEEDS) -> None:
    """Every method needs exactly one row per seed in every tier.

    An empty tier is allowed (NaN test_acc) but the row must exist, so that
    empty tiers are counted and not silently dropped.
    """
    expected = list(seeds)
    problems = []
    for ds in datasets:
        for me in methods:
            for bu in budgets:
                for ti in tiers:
                    sub = df[(df.dataset == ds) & (df.method == me)
                             & (df.budget == bu) & (df.tier == ti)]
                    got = sorted(sub["seed"].tolist())
                    if got != expected:
                        problems.append(
                            f"{ds} / {me} / budget {bu} / tier {ti}: "
                            f"missing {sorted(set(expected) - set(got))}, "
                            f"duplicated {sorted({s for s in got if got.count(s) > 1})}")
    if problems:
        shown = "\n  ".join(problems[:10])
        more = f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise ValueError(f"tier seed check failed:\n  {shown}{more}")


def _tier_values(df, dataset, method, budget, tier, seeds=SEEDS) -> np.ndarray:
    """Test accuracy ordered by seed; NaN marks an empty tier."""
    sub = df[(df.dataset == dataset) & (df.method == method)
             & (df.budget == budget) & (df.tier == tier)]
    if sub["seed"].duplicated().any():
        raise ValueError(
            f"duplicate seeds for {dataset} / {method} / {budget} / tier {tier}")
    series = sub.set_index("seed")["test_acc"].reindex(list(seeds))
    return series.to_numpy(dtype=float)


def _describe(x: np.ndarray) -> dict:
    """Mean, std, median, quartiles of the non-empty values (NaN if none)."""
    v = x[~np.isnan(x)]
    if v.size == 0:
        return dict(mean=np.nan, std=np.nan, median=np.nan, q1=np.nan, q3=np.nan)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    std = v.std(ddof=1) if v.size > 1 else np.nan
    return dict(mean=v.mean(), std=std, median=med, q1=q1, q3=q3)


def tier_summary(df, methods=TIER_METHODS, datasets=DATASETS,
                 budgets=BUDGETS, tiers=TIERS, seeds=SEEDS) -> pd.DataFrame:
    """Mean ± std and median (IQR) of test accuracy per tier.

    Empty tiers are counted (n_empty) and left out of the mean; a cell where
    every run is empty is shown as 'empty'.
    """
    rows = []
    for ds in datasets:
        for bu in budgets:
            for ti in tiers:
                for me in methods:
                    x = _tier_values(df, ds, me, bu, ti, seeds)
                    d = _describe(x)
                    n_valid = int((~np.isnan(x)).sum())
                    if n_valid == 0:
                        pm, mi = "empty", "empty"
                    else:
                        pm = mean_std_text(x[~np.isnan(x)], digits=2) \
                            if n_valid > 1 else f"{d['mean']:.2f} (n=1)"
                        mi = f"{d['median']:.2f} ({d['q1']:.2f}-{d['q3']:.2f})"
                    rows.append({
                        "dataset": ds, "budget": bu, "tier": ti, "method": me,
                        "n_runs": len(x), "n_valid": n_valid,
                        "n_empty": len(x) - n_valid,
                        "mean": d["mean"], "std": d["std"],
                        "median": d["median"], "q1": d["q1"], "q3": d["q3"],
                        "mean_pm_std": pm, "median_iqr": mi,
                    })
    return pd.DataFrame(rows)


def tier_compare_table(df, budget, opponents=BASELINES, reference=REFERENCE,
                       datasets=DATASETS, tiers=TIERS, seeds=SEEDS,
                       alpha=ALPHA) -> pd.DataFrame:
    """Reference vs each opponent on test accuracy, per dataset and tier.

    Only seeds where BOTH methods have a non-empty tier are paired. If no
    seed qualifies (or all differences are zero) the cell is untestable and
    gets p = 1, which makes it a tie. All cells of one budget form one Holm
    group.
    """
    rows = []
    for ds in datasets:
        for ti in tiers:
            ref_all = _tier_values(df, ds, reference, budget, ti, seeds)
            for opp in opponents:
                opp_all = _tier_values(df, ds, opp, budget, ti, seeds)
                ok = ~np.isnan(ref_all) & ~np.isnan(opp_all)
                n_pairs = int(ok.sum())
                if n_pairs == 0:
                    stat, p = 0.0, 1.0
                    ref_m = opp_m = np.nan
                else:
                    stat, p = paired_wilcoxon(ref_all[ok], opp_all[ok])
                    ref_m, opp_m = ref_all[ok].mean(), opp_all[ok].mean()
                rows.append({
                    "metric": "test_acc", "budget": budget, "dataset": ds,
                    "tier": ti, "reference": reference, "opponent": opp,
                    "n_pairs": n_pairs,
                    "ref_empty": int(np.isnan(ref_all).sum()),
                    "opp_empty": int(np.isnan(opp_all).sum()),
                    "ref_mean_paired": ref_m, "opp_mean_paired": opp_m,
                    "statistic": stat, "p_raw": p,
                    "note": "" if n_pairs else "untestable: no paired non-empty seeds",
                })
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_correct(table["p_raw"].to_numpy())
    table["outcome"] = [
        "=" if r.n_pairs == 0
        else outcome(r.p_holm, r.ref_mean_paired, r.opp_mean_paired, True, alpha)
        for r in table.itertuples()
    ]
    return table


# --------------------------------------------------------------------------
# Paper-ready layout
# --------------------------------------------------------------------------

def paper_ready(table: pd.DataFrame) -> pd.DataFrame:
    """Wide table for the paper: one row per dataset, one column per opponent.

    Each cell reads 'opponent mean ± std [outcome]'; the reference's own
    mean ± std is in the first column. Works for compare_table outputs.
    """
    rows = []
    for ds, g in table.groupby("dataset", sort=False):
        row = {"dataset": ds,
               table["reference"].iloc[0]: g["ref_mean_pm_std"].iloc[0]}
        for r in g.itertuples():
            row[r.opponent] = f"{r.opp_mean_pm_std} [{r.outcome}]"
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Build every table and save it
# --------------------------------------------------------------------------

def build_all(df: pd.DataFrame, out_dir: str | Path,
              tiers: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Check the data, build all tables, write them as CSV files.

    `tiers` is optional: pass the tier DataFrame to also build the
    test-accuracy-per-tier tables.
    """
    strict_methods = [
        m for m in [REFERENCE, *BASELINES, *ABLATIONS] if m != "NSGA-II-CacheOff"
    ]
    check_complete(df, methods=strict_methods)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}

    tables["main_hv_1000_vs_baselines"] = main_table(df)

    for metric in METRICS:
        for budget in BUDGETS:
            tables[f"compare_{metric}_{budget}_baselines"] = compare_table(
                df, metric, budget, BASELINES)
            tables[f"compare_{metric}_{budget}_ablation"] = compare_table(
                df, metric, budget, ABLATIONS)
        tables[f"summary_{metric}"] = summary_table(df, metric)

    # NSGA-II-Diversity runs on CIFAR-10 only
    div = df[df.method == "NSGA-II-Diversity"]
    if not div.empty:
        div_ds = [d for d in DATASETS if d in set(div.dataset)]
        check_complete(df, datasets=div_ds, methods=[REFERENCE, "NSGA-II-Diversity"])
        for metric in METRICS:
            for budget in BUDGETS:
                tables[f"compare_{metric}_{budget}_diversity"] = compare_table(
                    df, metric, budget, ["NSGA-II-Diversity"], datasets=div_ds)

    # main_ duplicates compare_hv_1000_baselines, so it is left out of W/T/L
    wtl_source = pd.concat(
        [t for k, t in tables.items() if k.startswith("compare_")],
        ignore_index=True)
    tables["win_tie_loss_summary"] = win_tie_loss_summary(wtl_source)

    for k in [k for k in tables if k.startswith("compare_")]:
        tables[f"paper_{k[len('compare_'):]}"] = paper_ready(tables[k])

    if tiers is not None:
        tier_budgets = sorted(int(b) for b in tiers["budget"].unique())
        check_tiers_complete(tiers, budgets=tier_budgets)
        tables["tier_summary"] = tier_summary(tiers, budgets=tier_budgets)
        for budget in tier_budgets:
            tables[f"tier_compare_{budget}_baselines"] = tier_compare_table(
                tiers, budget)
        tables["tier_win_tie_loss_summary"] = win_tie_loss_summary(
            pd.concat([tables[f"tier_compare_{b}_baselines"] for b in tier_budgets],
                      ignore_index=True))

    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scores", default=DEFAULT_SCORES_PATH,
                        help="HV/IGD per-seed scores CSV")
    parser.add_argument("--tiers", default=DEFAULT_TIERS_PATH,
                        help="test accuracy per FLOPs tier CSV or JSON")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR)
    parser.add_argument("--phase3", action="store_true", help="build Phase 3 families only")
    parser.add_argument("--metric", choices=("hv", "igd"), default="hv")
    parser.add_argument("--include-constrained", action="store_true")
    parser.add_argument("--include-optional", action="store_true")
    args = parser.parse_args()

    if args.phase3:
        tables = phase3_family_tables(load_scores(args.scores, phase3=True), args.metric,
                                      include_constrained=args.include_constrained,
                                      include_optional=args.include_optional)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for family, table in tables.items():
            table.to_csv(out / f"phase3_{family}_{args.metric}.csv", index=False)
        return

    tiers = None
    if Path(args.tiers).exists():
        tiers = (load_tiers_json(args.tiers) if args.tiers.endswith(".json")
                 else load_tiers(args.tiers))
    else:
        print(f"note: tier file '{args.tiers}' not found, tier tables skipped")
    tables = build_all(load_scores(args.scores), args.out, tiers)
    print(f"wrote {len(tables)} tables to {args.out}")
    print(tables["win_tie_loss_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
