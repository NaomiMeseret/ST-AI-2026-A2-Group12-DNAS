"""D2c worked walkthrough for one NSGA-II iteration (6-D main text + 2-D toy mode for OQ12)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hashing.canonical import canonical_hash, canonical_representative
from src.operators import crossover, mutate
from src.representation.encoding import as_arch, from_index, to_index
from src.representation.repair import is_connected, repair_connectivity
from src.selection.constrained_environmental import constrained_environmental_selection
from src.selection.constrained_selection import (
    constrained_non_dominated_sort,
    crowding_distance_by_front,
)
from src.selection.crowding_distance import crowding_distance
from src.selection.environmental_selection import environmental_selection
from src.selection.non_dominated_sort import fast_non_dominated_sort


DEFAULT_6D_PARENTS: tuple[tuple[int, ...], ...] = (
    (3, 0, 0, 0, 2, 0),  # 0->1 conv3x3, 1->3 conv1x1
    (2, 1, 0, 3, 0, 2),  # multi-path cell
    (4, 2, 1, 0, 3, 1),  # higher FLOPs / mixed ops
    (0, 0, 2, 0, 1, 0),  # disconnected cell (0->1/0->2/0->3 all 0)
)

DEFAULT_TOY2D_PARENTS: tuple[tuple[int, ...], ...] = (
    (1, 3),
    (2, 2),
    (3, 1),
    (4, 2),
)


def _load_lookup_table(lookup_csv: Path | None) -> dict[int, tuple[float, float]]:
    if lookup_csv is None or not lookup_csv.exists():
        return {}
    table: dict[int, tuple[float, float]] = {}
    with lookup_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            key = int(row["arch_id"]) if "arch_id" in row else idx
            f1 = float(row.get("val_error", row.get("f1")))
            f2 = float(row.get("flops", row.get("f2")))
            table[key] = (f1, f2)
    return table


def _eval_6d(arch: tuple[int, ...], table: dict[int, tuple[float, float]]) -> tuple[float, float]:
    idx = to_index(arch)
    if idx in table:
        return table[idx]
    # Deterministic fallback when exhaustive_lookup.csv is not supplied
    active = sum(1 for v in arch if v != 0)
    conv_cost = sum(3.0 if v == 3 else (1.5 if v == 2 else (0.5 if v in (1, 4) else 0.0)) for v in arch)
    f1 = round(0.45 - 0.04 * active + 0.01 * (arch[0] - arch[5]), 6)
    f2 = round(8.0 + 12.5 * conv_cost, 6)
    return (max(0.05, f1), max(1.0, f2))


def _eval_toy2d(vec: tuple[int, ...]) -> tuple[float, float]:
    x0, x1 = vec
    f1 = round(0.05 * (x0 - 4) ** 2 + 0.02 * (x1 - 1) ** 2 + 0.10, 6)
    f2 = round(1.0 + 0.4 * x0 + 0.9 * x1, 6)
    return (f1, f2)


def _toy2d_crossover(
    p1: tuple[int, int],
    p2: tuple[int, int],
    rng: np.random.Generator,
    pc: float,
) -> tuple[tuple[int, int], tuple[int, int]]:
    if float(rng.random()) >= pc:
        return p1, p2
    mask = rng.random(2) < 0.5
    c1 = tuple(int(p2[k] if mask[k] else p1[k]) for k in range(2))
    c2 = tuple(int(p1[k] if mask[k] else p2[k]) for k in range(2))
    return c1, c2


def _toy2d_mutate(vec: tuple[int, int], rng: np.random.Generator, pm: float) -> tuple[int, int]:
    out = list(vec)
    for k in range(2):
        if float(rng.random()) < pm:
            choices = [c for c in range(5) if c != out[k]]
            out[k] = int(choices[int(rng.integers(len(choices)))])
    return (out[0], out[1])


def _format_crowding(val: float) -> str | float:
    return "inf" if np.isinf(val) else round(float(val), 6)


def run_walkthrough(
    *,
    mode: str = "6d",
    seed: int = 0,
    pc: float = 0.9,
    pm: float = 1.0 / 6.0,
    cdp_enabled: bool = False,
    latency_cap: float = 10.0,
    lookup_csv: Path | None = Path("data/exhaustive_lookup.csv"),
    synthetic: bool = False,
) -> dict[str, Any]:
    if mode not in ("6d", "toy2d"):
        raise ValueError("mode must be '6d' or 'toy2d'")

    rng = np.random.default_rng(seed)
    table = {} if (synthetic or mode == "toy2d") else _load_lookup_table(lookup_csv)
    eval_source = "exhaustive_lookup" if table else ("toy2d_quadratic" if mode == "toy2d" else "deterministic_fallback")

    parents = list(DEFAULT_6D_PARENTS if mode == "6d" else DEFAULT_TOY2D_PARENTS)
    mu = len(parents)

    def eval_fn(x: tuple[int, ...]) -> tuple[float, float]:
        return _eval_6d(x, table) if mode == "6d" else _eval_toy2d(x)

    def violation_fn(x: tuple[int, ...]) -> float:
        if not cdp_enabled:
            return 0.0
        proxy_latency = float(sum(x))
        return max(0.0, proxy_latency - latency_cap)

    parent_records: list[dict[str, Any]] = []
    for idx, p in enumerate(parents):
        f1, f2 = eval_fn(p)
        rec: dict[str, Any] = {
            "label": f"P{idx}",
            "encoding": list(p),
            "f1": f1,
            "f2": f2,
            "violation": violation_fn(p),
        }
        if mode == "6d":
            rec["index"] = to_index(p)
            rec["connected"] = is_connected(p)
            rec["canonical_hash"] = canonical_hash(as_arch(p))
            rec["canonical_representative"] = list(canonical_representative(as_arch(p)))
        parent_records.append(rec)

    offspring: list[tuple[int, ...]] = []
    variation_steps: list[dict[str, Any]] = []
    pair_indices = [(0, 1), (2, 3)]
    for pair_id, (i, j) in enumerate(pair_indices):
        p1, p2 = parents[i], parents[j]
        if mode == "6d":
            c1_raw, c2_raw = crossover(p1, p2, rng, pc=pc)
        else:
            c1_raw, c2_raw = _toy2d_crossover(p1, p2, rng, pc=pc)
        for child_slot, child_raw in enumerate((c1_raw, c2_raw)):
            if mode == "6d":
                mutated = mutate(child_raw, rng, pm=pm, enabled=True)
                was_disconnected = not is_connected(mutated)
                final_child = repair_connectivity(mutated, rng) if was_disconnected else mutated
                step_rec: dict[str, Any] = {
                    "pair": [f"P{i}", f"P{j}"],
                    "label": f"Q{pair_id * 2 + child_slot}",
                    "crossover_child": list(child_raw),
                    "mutated_child": list(mutated),
                    "was_disconnected": was_disconnected,
                    "final_encoding": list(final_child),
                    "repaired": was_disconnected and (final_child != mutated),
                    "canonical_hash": canonical_hash(as_arch(final_child)),
                }
            else:
                mutated = _toy2d_mutate(child_raw, rng, pm=max(pm, 0.5))
                final_child = mutated
                step_rec = {
                    "pair": [f"P{i}", f"P{j}"],
                    "label": f"Q{pair_id * 2 + child_slot}",
                    "crossover_child": list(child_raw),
                    "mutated_child": list(mutated),
                    "was_disconnected": False,
                    "final_encoding": list(final_child),
                    "repaired": False,
                }
            offspring.append(final_child)
            variation_steps.append(step_rec)

    offspring_records: list[dict[str, Any]] = []
    for idx, q in enumerate(offspring):
        f1, f2 = eval_fn(q)
        rec = {
            "label": f"Q{idx}",
            "encoding": list(q),
            "f1": f1,
            "f2": f2,
            "violation": violation_fn(q),
        }
        if mode == "6d":
            rec["index"] = to_index(q)
            rec["connected"] = is_connected(q)
            rec["canonical_hash"] = canonical_hash(as_arch(q))
            rec["canonical_representative"] = list(canonical_representative(as_arch(q)))
        offspring_records.append(rec)

    combined_records = parent_records + offspring_records
    F = np.asarray([[r["f1"], r["f2"]] for r in combined_records], dtype=float)
    violations = np.asarray([r["violation"] for r in combined_records], dtype=float)

    if cdp_enabled:
        fronts, ranks = constrained_non_dominated_sort(F, violations)
        crowding_all = crowding_distance_by_front(F, fronts)
        survivor_indices, _, _ = constrained_environmental_selection(F, violations, mu)
    else:
        fronts = fast_non_dominated_sort(F)
        ranks = np.empty(len(F), dtype=np.int64)
        crowding_all = np.zeros(len(F), dtype=float)
        for rank_idx, front in enumerate(fronts):
            ranks[front] = rank_idx
            cd = crowding_distance(F, front)
            for pos, row_idx in enumerate(front):
                crowding_all[int(row_idx)] = cd[pos]
        X_arg = np.asarray([r["encoding"] for r in combined_records], dtype=np.int64) if mode == "6d" else None
        survivor_indices = environmental_selection(F, mu, X=X_arg)

    survivor_set = {int(i) for i in survivor_indices}
    merged_rows: list[dict[str, Any]] = []
    for row_idx, rec in enumerate(combined_records):
        merged_rows.append({
            **rec,
            "row": row_idx,
            "source": "P_t" if row_idx < mu else "Q_t",
            "front_rank": int(ranks[row_idx]) + 1,
            "crowding_distance": _format_crowding(float(crowding_all[row_idx])),
            "selected": row_idx in survivor_set,
        })

    front_summary = [
        {
            "front_rank": rank_idx + 1,
            "labels": [combined_records[int(i)]["label"] for i in front],
            "rows": [int(i) for i in front],
        }
        for rank_idx, front in enumerate(fronts)
    ]

    return {
        "mode": mode,
        "seed": seed,
        "mu": mu,
        "cdp_enabled": cdp_enabled,
        "latency_cap": latency_cap if cdp_enabled else None,
        "eval_source": eval_source,
        "parents": parent_records,
        "variation_steps": variation_steps,
        "merged_R_t": merged_rows,
        "fronts": front_summary,
        "survivors": [merged_rows[int(i)]["label"] for i in survivor_indices],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="D2c worked NSGA-II iteration walkthrough.")
    parser.add_argument("--mode", choices=("6d", "toy2d"), default="6d")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pc", type=float, default=0.9)
    parser.add_argument("--pm", type=float, default=1.0 / 6.0)
    parser.add_argument("--cdp", action="store_true", help="Enable latency-cap CDP selection.")
    parser.add_argument("--latency-cap", type=float, default=10.0)
    parser.add_argument("--lookup-csv", type=Path, default=Path("data/exhaustive_lookup.csv"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    result = run_walkthrough(
        mode=args.mode,
        seed=args.seed,
        pc=args.pc,
        pm=args.pm,
        cdp_enabled=args.cdp,
        latency_cap=args.latency_cap,
        lookup_csv=args.lookup_csv,
        synthetic=args.synthetic,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"D2c NSGA-II walkthrough OK | mode={result['mode']} | eval={result['eval_source']} | "
        f"fronts={len(result['fronts'])} | survivors={result['survivors']}"
    )
    for row in result["merged_R_t"]:
        mark = "*" if row["selected"] else " "
        print(
            f"  [{mark}] {row['label']} ({row['source']}) enc={row['encoding']} "
            f"f1={row['f1']:.6f} f2={row['f2']:.4f} F{row['front_rank']} cd={row['crowding_distance']}"
        )


if __name__ == "__main__":
    main()
