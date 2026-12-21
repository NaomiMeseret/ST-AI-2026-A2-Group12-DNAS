import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt

# TODO(B0/B3, Mahi): Confirm summary record keys and feasibility/IGD sentinel values
# TODO(M1, B1): Guard infeasible-IGD rows once K1/feasibility contract is frozen


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def _open_maybe_gz(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def discover_logs(logs_dir: Path) -> list[dict]:
    rows: list[dict] = []
    if not logs_dir.exists():
        return rows
    candidates = sorted(
        list(logs_dir.rglob("*.jsonl")) + list(logs_dir.rglob("*.jsonl.gz"))
    )
    for path in candidates:
        summary = None
        gens = []
        try:
            with _open_maybe_gz(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    rtype = rec.get("type")
                    if rtype == "generation":
                        gens.append(rec)
                    elif rtype == "summary" and "method" in rec and "seed" in rec:
                        summary = rec
        except (OSError, json.JSONDecodeError):
            continue
        if summary is not None:
            row = {
                "path": str(path),
                "method": str(summary["method"]),
                "seed": int(summary["seed"]),
                "hv_fraction": summary.get("hv_fraction"),
                "igd": summary.get("igd"),
                "feasible": summary.get("feasible", True),
                "final_gen_hv": gens[-1].get("hv_fraction") if gens else summary.get("hv_fraction"),
            }
            rows.append(row)
    return rows


def rank_biserial_from_diffs(diffs: np.ndarray) -> float:
    non_zero = diffs[diffs != 0]
    if len(non_zero) == 0:
        return 0.0
    pos = float(np.sum(non_zero > 0))
    neg = float(np.sum(non_zero < 0))
    return (pos - neg) / float(len(non_zero))


def compute_paired_stats(df: pd.DataFrame, metric: str = "hv_fraction") -> pd.DataFrame:
    methods = sorted(df["method"].unique())
    records = []
    raw_pvals = []
    pairs = []

    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            a, b = methods[i], methods[j]
            piv = df.pivot(index="seed", columns="method", values=metric).dropna(subset=[a, b])
            if piv.empty:
                continue
            diffs = piv[a].to_numpy(dtype=float) - piv[b].to_numpy(dtype=float)
            non_zero = diffs[diffs != 0]
            wins = int(np.sum(diffs > 0))
            ties = int(np.sum(diffs == 0))
            losses = int(np.sum(diffs < 0))
            if len(non_zero) == 0:
                stat, p_raw = 0.0, 1.0
            else:
                res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="approx", correction=False)
                stat, p_raw = float(res.statistic), float(res.pvalue)
            raw_pvals.append(p_raw)
            pairs.append((a, b, len(piv), stat, p_raw, rank_biserial_from_diffs(diffs), wins, ties, losses))

    p_holm = holm_bonferroni(raw_pvals)
    for (a, b, n, stat, p_raw, rbc, wins, ties, losses), p_adj in zip(pairs, p_holm):
        records.append({
            "metric": metric,
            "method_a": a,
            "method_b": b,
            "n_pairs": n,
            "w_stat": stat,
            "p_raw": p_raw,
            "p_holm": p_adj,
            "rank_biserial": rbc,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "status": "identical" if n > 0 and wins == 0 and losses == 0 else "ok",
        })
    return pd.DataFrame(records)


def save_plots(df: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    methods = sorted(df["method"].unique())

    # 1. Convergence (mean)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for m in methods:
        sub = df[df["method"] == m].sort_values("seed")
        ax.plot(sub["seed"], sub["final_gen_hv"], marker="o", markersize=3, label=m)
    ax.set_title("Convergence (Mean Proxy)")
    ax.set_xlabel("Seed")
    ax.set_ylabel("HV Fraction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "convergence_mean.svg")
    plt.close(fig)

    # 2. Convergence (median)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    med = df.groupby("method")["hv_fraction"].median()
    ax.bar(med.index, med.values)
    ax.set_title("Median HV Fraction")
    ax.set_ylabel("HV Fraction")
    fig.tight_layout()
    fig.savefig(fig_dir / "convergence_median.svg")
    plt.close(fig)

    # 3. Variance / HV deficit
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    deficit = 1.0 - df.groupby("method")["hv_fraction"].mean()
    ax.bar(deficit.index, deficit.values)
    ax.set_title("Mean HV Deficit (1 - HV)")
    ax.set_ylabel("Deficit")
    fig.tight_layout()
    fig.savefig(fig_dir / "variance_hv_deficit.svg")
    plt.close(fig)

    # 4. Boxplot HV fraction
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    data = [df[df["method"] == m]["hv_fraction"].dropna().to_numpy() for m in methods]
    ax.boxplot(data, tick_labels=methods)
    ax.set_title("HV Fraction Distribution")
    ax.set_ylabel("HV Fraction")
    fig.tight_layout()
    fig.savefig(fig_dir / "boxplot_hv_fraction.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze B0/B3 JSONL logs for C1.")
    parser.add_argument("--logs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = discover_logs(args.logs_dir)
    if not rows:
        print(f"No JSONL/JSONL.gz logs with summary records found under {args.logs_dir}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "summary_metrics.csv", index=False)

    stats_hv = compute_paired_stats(df, metric="hv_fraction")
    stats_hv.to_csv(args.out_dir / "wilcoxon_results.csv", index=False)

    save_plots(df, args.out_dir / "figures")
    print(f"Wrote {len(df)} run rows and {len(stats_hv)} paired tests to {args.out_dir}")


if __name__ == "__main__":
    main()