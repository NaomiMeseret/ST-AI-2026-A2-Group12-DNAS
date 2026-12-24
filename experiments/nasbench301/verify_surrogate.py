"""Verify the NAS-Bench-301 v1.0 surrogate on YOUR machine (task A.1). Not run in the
sandbox where this code was written. Usage:

    python experiments/nasbench301/verify_surrogate.py [--model-dir DIR] [--n 200] [--out FILE]

Checks (each printed PASS/FAIL, exit code 1 on any FAIL):
  1. package imports and the model directory loads
  2. predictions are finite and within 0..100 percent
  2a. predictions use percentage units rather than fractions in 0..1
  3. determinism: the same genotype gives the same value twice
  4. spread: the predictions on random genotypes are not constant
  5. sanity: an all-pooling cell is predicted lower than an all-sep_conv_3x3 cell (informal)
  6. order of the two inputs of a node does not change the prediction (justifies the
     sorted-input normal form; if this FAILS, say so in the paper: the normal form then
     changes the queried architecture)
It also writes the package version, model path and results to --out (JSON).
"""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmarks.nasbench301 import (  # noqa: E402
    Genotype, NB301Evaluator, decode, random_architecture,
)
from src.benchmarks.nasbench301.surrogate import OfficialSurrogate  # noqa: E402


def swapped(g: Genotype) -> Genotype:
    def sw(cell):
        out = list(cell)
        for i in range(0, 8, 2):
            out[i], out[i + 1] = out[i + 1], out[i]
        return out
    return Genotype(sw(g.normal), g.normal_concat, sw(g.reduce), g.reduce_concat)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="results/nasbench301/surrogate_verification.json")
    args = ap.parse_args()

    sur = OfficialSurrogate(args.model_dir)
    try:
        version = package_version("nasbench301")
    except PackageNotFoundError:
        version = "unknown"
    rng = np.random.default_rng(0)
    archs = [random_architecture(rng) for _ in range(args.n)]
    preds = np.array([sur.predict(decode(a)) for a in archs])
    again = np.array([sur.predict(decode(a)) for a in archs[:20]])
    swap_diff = max(abs(sur.predict(decode(a)) - sur.predict(swapped(decode(a)))) for a in archs[:50])

    pool = tuple(([0, 0, 1, 0] * 4)) * 2
    sep = tuple(([0, 3, 1, 3] * 4)) * 2
    results = {
        "loads": True,
        "finite_and_in_range": bool(np.isfinite(preds).all() and ((preds >= 0) & (preds <= 100)).all()),
        "percentage_scale": bool(float(preds.max()) > 1.0),
        "deterministic": bool(np.array_equal(preds[:20], again)),
        "not_constant": bool(preds.std() > 1e-6),
        "pool_below_sep": bool(sur.predict(decode(pool)) < sur.predict(decode(sep))),
        "input_order_invariant": bool(swap_diff < 1e-9),
    }
    stats = {"n": args.n, "acc_min": float(preds.min()), "acc_mean": float(preds.mean()),
             "acc_max": float(preds.max()), "max_abs_swap_difference": float(swap_diff)}
    ev = NB301Evaluator(sur)
    objs = [ev.evaluate(a) for a in archs[:10]]
    stats["example_objectives"] = [list(map(float, o)) for o in objs[:3]]
    for k, v in results.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print(stats)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"nasbench301_version": version, "model_dir": str(sur.path),
                               "checks": results, "stats": stats}, indent=2))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
