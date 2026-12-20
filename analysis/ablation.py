"""Ablation tables (T25): each variant vs nsga2_repair, paired on seeds 0-29. Run from the repo root:

    python -m analysis.ablation

Two-sided paired Wilcoxon (zero differences dropped), Holm correction with ONE group per output table
(decision 9; Feven to confirm). A pair that stops before the budget is compared at the last common
checkpoint (decision 6). Cache-off is compared at equal benchmark CALLS (decision 5).
Win/Tie/Loss is from the point of view of the full method: wins = nsga2_repair better.
"""
import argparse, pathlib
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

FULL = "nsga2_repair"
VARIANTS = ["nsga2_crossover_off", "nsga2_mutation_off", "nsga2_cache_off", "nsga2_no_repair"]
CACHE_OFF = "nsga2_cache_off"
TIE_TOL = 1e-12


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired_p(diff):
    d = np.asarray(diff)[np.abs(diff) > TIE_TOL]
    return 1.0 if len(d) == 0 else float(wilcoxon(d, alternative="two-sided").pvalue)


def common_checkpoint(df, dataset, budget, a, b):
    """Largest checkpoint <= budget reached by BOTH runs of every seed pair (None if a pair is missing)."""
    sub = df[(df.dataset == dataset) & df.method.isin([a, b]) & df.reached & (df.checkpoint <= budget)]
    best = None
    for _, g in sub.groupby("seed"):
        last = g.groupby("method").checkpoint.max()
        if set(last.index) != {a, b}:
            return None
        c = last.min()
        best = c if best is None else min(best, c)
    return best


def ablation_table(df, dataset, budget, metric="hv_frac"):
    rows = []
    for v in VARIANTS:
        cp = common_checkpoint(df, dataset, budget, FULL, v)
        if cp is None:
            continue
        pick = lambda m: df[(df.dataset == dataset) & (df.method == m) & (df.checkpoint == cp)].set_index("seed")[metric]
        a, b = pick(FULL), pick(v)
        seeds = sorted(set(a.index) & set(b.index))
        d = a[seeds].to_numpy() - b[seeds].to_numpy()
        hib = metric == "hv_frac"  # higher is better for HV, lower for IGD
        better = d > TIE_TOL if hib else d < -TIE_TOL
        worse = d < -TIE_TOL if hib else d > TIE_TOL
        q = lambda x: f"{np.median(x):.4f} ({np.percentile(x, 25):.4f} to {np.percentile(x, 75):.4f})"
        rows.append({"dataset": dataset, "variant": v, "budget": budget, "compared_at": int(cp),
                     "unit": "benchmark calls" if v == CACHE_OFF else "unique evaluations",
                     "n_pairs": len(seeds),
                     "full_mean_std": f"{a[seeds].mean():.4f} ± {a[seeds].std(ddof=1):.4f}",
                     "variant_mean_std": f"{b[seeds].mean():.4f} ± {b[seeds].std(ddof=1):.4f}",
                     "full_median_iqr": q(a[seeds]), "variant_median_iqr": q(b[seeds]),
                     "wins": int(better.sum()), "ties": int((~better & ~worse).sum()), "losses": int(worse.sum()),
                     "p_raw": paired_p(d)})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t.p_raw)
        t["significant"] = t.p_holm < 0.05
    return t


def main(metrics, outdir):
    df = pd.read_csv(metrics)
    out = pathlib.Path(outdir); out.mkdir(parents=True, exist_ok=True)
    for ds in sorted(df.dataset.unique()):
        for budget in (500, 1000):
            for metric in ("hv_frac", "igd"):
                t = ablation_table(df, ds, budget, metric)
                if len(t):
                    t.to_csv(out / f"ablation_{ds}_{budget}_{metric}.csv", index=False)
    print("tables ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/processed/metrics.csv")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args(); main(a.metrics, a.out)