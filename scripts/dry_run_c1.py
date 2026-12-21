import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

# TODO(B0, Mahi): Align synthetic schema keys with frozen docs/log_schema.md
# TODO(K1, Mahi): Add infeasible-IGD / feasibility flags once B0/M1 freezes


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scale = m - rank
        val = min(1.0, float(pvals[idx]) * scale)
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def make_synthetic_log(method: str, seed: int, budget: int = 500) -> list[dict]:
    rng = np.random.default_rng(seed + (0 if method == "Full" else 10_000))
    base_hv = 0.84 if method == "Full" else 0.79
    hv = float(np.clip(base_hv + rng.normal(0.0, 0.015), 0.0, 1.0))
    igd = float(max(0.005, (0.045 if method == "Full" else 0.075) + rng.normal(0.0, 0.008)))

    raw_evals = budget
    repeated = int(rng.integers(10, 45)) if method == "Full" else int(rng.integers(60, 140))
    unique_evals = max(1, raw_evals - repeated)
    charged_evals = raw_evals  # TODO(B0): verify Section 1.6 charged vs raw rule

    return [
        {"type": "header", "run_id": f"{method}_s{seed:02d}", "method": method, "seed": seed, "budget": budget},
        {"type": "event", "step": 1, "event": "init_done"},
        {"type": "generation", "gen": budget, "hv_fraction": round(hv * 0.96, 6), "igd": round(igd * 1.08, 6)},
        {
            "type": "summary",
            "method": method,
            "seed": seed,
            "budget": budget,
            "hv_fraction": round(hv, 6),
            "igd": round(igd, 6),
            "feasible": True,
            "accounting": {
                "raw": raw_evals,
                "charged": charged_evals,
                "unique": unique_evals,
                "repeated": repeated,
            },
        },
    ]


def check_accounting(summary: dict) -> list[str]:
    issues = []
    acc = summary.get("accounting") or {}
    raw = acc.get("raw")
    charged = acc.get("charged")
    unique = acc.get("unique")
    repeated = acc.get("repeated")
    if None in (raw, charged, unique, repeated):
        return ["missing_accounting_fields"]
    if unique + repeated != raw:
        issues.append(f"unique+repeated({unique+repeated})!=raw({raw})")
    if charged < 0 or raw < 0:
        issues.append("negative_eval_count")
    return issues


def run_dry_run(out_dir: Path, seeds: int = 30) -> None:
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    full_hv, hashoff_hv = [], []
    accounting_issues = 0

    for seed in range(seeds):
        for method, bucket in (("Full", full_hv), ("HashOff", hashoff_hv)):
            records = make_synthetic_log(method, seed)
            out_path = logs_dir / f"{method}_s{seed:02d}.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
            issues = check_accounting(records[-1])
            accounting_issues += len(issues)
            bucket.append(records[-1]["hv_fraction"])

    diffs = np.array(full_hv) - np.array(hashoff_hv)
    non_zero = diffs[diffs != 0]
    if len(non_zero) == 0:
        stat, p_raw = 0.0, 1.0
    else:
        res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="approx", correction=False)
        stat, p_raw = float(res.statistic), float(res.pvalue)

    p_holm = holm_bonferroni([p_raw])[0]
    print(
        f"Dry run OK | n={seeds} paired seeds | Full vs HashOff | "
        f"W={stat:.2f}, p_raw={p_raw:.4g}, p_holm={p_holm:.4g} | "
        f"accounting_issues={accounting_issues} | logs={logs_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic B0 logs and run C1 dry-run check.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/processed/c1_dry_run"))
    parser.add_argument("--seeds", type=int, default=30)
    args = parser.parse_args()
    run_dry_run(args.out_dir, args.seeds)


if __name__ == "__main__":
    main()