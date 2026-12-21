"""CLI: turn raw run logs into one metrics table (T15). Run from the repo root:

    python -m analysis.compute_metrics

Layout (matches the repo):
  results/raw/<dataset>/<method>/seed_NN.evals.jsonl     one record per evaluation, in order
  results/processed/exact/<dataset>.json                 Naomi's exact-front artifact
Datasets: cifar10, cifar100, ImageNet16-120. Methods = folder names (nsga2_repair, rea, ...).
Cache-off runs are counted in benchmark calls; every other method in unique architectures.

Each evals record must carry an architecture id and its objectives. Accepted names:
  id: "index" | "arch" | "encoding"      f1: "f1" | "error"      f2: "f2" | "flops"
Anything else stops the script with the keys it found, so nothing is guessed.
"""
import argparse, csv, json, pathlib, re, sys
from analysis.metrics import metrics_at, load_exact, infeasible_on_front

BUDGETS = [500, 1000]
STEP = 40
CACHE_OFF = "nsga2_cache_off"
ID_KEYS, F1_KEYS, F2_KEYS = ("index", "arch", "encoding"), ("f1", "error"), ("f2", "flops")


def _pick(rec, keys, what, path):
    for k in keys:
        if k in rec:
            return rec[k]
    sys.exit(f"{path}: cannot find {what} in record with keys {sorted(rec)}; expected one of {keys}")


def load_history(path):
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out.append({"key": json.dumps(_pick(r, ID_KEYS, "architecture id", path)),
                        "f1": float(_pick(r, F1_KEYS, "validation error", path)),
                        "f2": float(_pick(r, F2_KEYS, "FLOPs", path))})
    return out


def main(raw, exact_dir, out):
    rows = []
    for ds_dir in sorted(p for p in pathlib.Path(raw).iterdir() if p.is_dir()):
        exact_file = pathlib.Path(exact_dir) / f"{ds_dir.name}.json"
        if not exact_file.exists():
            print(f"skip {ds_dir.name}: no exact front at {exact_file}"); continue
        front, ranges = load_exact(exact_file)
        bad = infeasible_on_front(front)
        if bad:
            print(f"note: {ds_dir.name} exact front has {len(bad)} infeasible record(s); kept in the HV/IGD reference")
        for m_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            mode = "calls" if m_dir.name == CACHE_OFF else "unique"
            logs = sorted(m_dir.glob("seed_*.evals.jsonl"))
            repeats = 0
            for log in logs:
                seed = int(re.match(r"seed_(\d+)", log.name).group(1))
                hist = load_history(log)
                repeats += len(hist) - len({h["key"] for h in hist})
                for n in sorted(set(BUDGETS) | set(range(STEP, 1000 + 1, STEP))):
                    m = metrics_at(hist, n, front, ranges, mode)
                    rows.append({"dataset": ds_dir.name, "method": m_dir.name, "seed": seed, "checkpoint": n,
                                 "count": mode, "main_budget": n in BUDGETS, **m})
            if m_dir.name == CACHE_OFF and logs and repeats == 0:
                print(f"WARNING: {ds_dir.name}/{CACHE_OFF} logs contain no repeated architectures; "
                      "check that repeated benchmark calls are logged")
    if not rows:
        sys.exit("no runs found")
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--exact", default="results/processed/exact")
    ap.add_argument("--out", default="results/processed/metrics.csv")
    a = ap.parse_args(); main(a.raw, a.exact, a.out)