"""CLI: turn raw run logs into one metrics table (T15).

Assumed layout (confirm with Mahi / Naomi):
  results/raw/<dataset>__<method>/seed_<s>.jsonl   one JSON record per benchmark call, in order:
                                                   {"arch": ..., "error": float, "flops": float}
  results/processed/exact/<dataset>.json           {"ranges": {f1_min,f1_max,f2_min,f2_max},
                                                    "front": [{"index","encoding","objectives":[f1,f2],"feasible"}, ...]}
Output: CSV with HV fraction and IGD at 500, 1000 and every 40 checkpoints (40..1000).
Cache-off runs are counted in benchmark calls; every other method in unique architectures.
"""
import argparse, csv, json, pathlib
from analysis.metrics import metrics_at, infeasible_on_front

BUDGETS = [500, 1000]
STEP = 40
CACHE_OFF = "NSGA-II-CacheOff"


def load_history(path):
    with open(path) as f:
        return [{"arch": str(r["arch"]), "error": r["error"], "flops": r["flops"]}
                for r in map(json.loads, f) if "arch" in r]


def main(raw, exact_dir, out):
    rows = []
    for cfg in sorted(pathlib.Path(raw).iterdir()):
        if not cfg.is_dir() or "__" not in cfg.name:
            continue
        dataset, method = cfg.name.split("__", 1)
        ex = json.load(open(pathlib.Path(exact_dir) / f"{dataset}.json"))
        if infeasible_on_front(ex["front"]):
            print(f"note: {dataset} exact front has {len(infeasible_on_front(ex['front']))} infeasible record(s); kept in HV/IGD reference")
        mode = "calls" if method == CACHE_OFF else "unique"
        for log in sorted(cfg.glob("seed_*.jsonl")):
            seed = int(log.stem.split("_")[1])
            hist = load_history(log)
            for n in sorted(set(BUDGETS) | set(range(STEP, 1000 + 1, STEP))):
                m = metrics_at(hist, n, ex["front"], ex["ranges"], mode)
                rows.append({"dataset": dataset, "method": method, "seed": seed, "checkpoint": n,
                             "count": mode, "main_budget": n in BUDGETS, **m})
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--exact", default="results/processed/exact")
    ap.add_argument("--out", default="results/processed/metrics.csv")
    a = ap.parse_args()
    main(a.raw, a.exact, a.out)