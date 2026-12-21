"""D2c worked walkthrough for one MOACO + discrete MOPSO guided-variation step."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.walkthrough_nsga2_iteration import (
    DEFAULT_6D_PARENTS,
    DEFAULT_TOY2D_PARENTS,
    _eval_6d,
    _eval_toy2d,
    _load_lookup_table,
)
from src.hashing.canonical import canonical_hash
from src.representation.encoding import N_OPS, as_arch, to_index
from src.representation.repair import is_connected, repair_connectivity
from src.selection.crowding_distance import crowding_distance
from src.selection.non_dominated_sort import fast_non_dominated_sort


def _moaco_step(
    parents: list[tuple[int, ...]],
    front_indices: list[int],
    rng: np.random.Generator,
    *,
    dim: int,
    rho: float,
    alpha: float,
    deposit: float,
) -> dict[str, Any]:
    tau = np.ones((dim, N_OPS), dtype=float)
    tau_evap = (1.0 - rho) * tau
    tau_updated = tau_evap.copy()
    for idx in front_indices:
        enc = parents[idx]
        for pos, op in enumerate(enc):
            tau_updated[pos, op] += deposit

    weights = np.power(tau_updated, alpha)
    probs = weights / weights.sum(axis=1, keepdims=True)
    sampled = tuple(int(rng.choice(N_OPS, p=probs[pos])) for pos in range(dim))

    if dim == 6:
        disconnected = not is_connected(sampled)
        repaired = repair_connectivity(sampled, rng) if disconnected else sampled
    else:
        disconnected = False
        repaired = sampled

    return {
        "front_members": [f"P{i}" for i in front_indices],
        "rho": rho,
        "alpha": alpha,
        "deposit": deposit,
        "tau_after_update": np.round(tau_updated, 6).tolist(),
        "sampling_probs": np.round(probs, 6).tolist(),
        "sampled_encoding": list(sampled),
        "was_disconnected": disconnected,
        "final_encoding": list(repaired),
        "repaired": disconnected and (repaired != sampled),
    }


def _mopso_step(
    parents: list[tuple[int, ...]],
    F: np.ndarray,
    front_indices: list[int],
    rng: np.random.Generator,
    *,
    dim: int,
    w: float,
    c1: float,
    c2: float,
) -> dict[str, Any]:
    front_arr = np.asarray(front_indices, dtype=np.int64)
    cd = crowding_distance(F, front_arr)
    best_pos = int(np.argmax(cd))
    leader_idx = int(front_arr[best_pos])
    leader = parents[leader_idx]

    # Target particle P0 and a deterministic personal best distinct from P0 when possible
    particle_idx = 0
    particle = parents[particle_idx]
    pbest = parents[1] if len(parents) > 1 and np.all(F[1] <= F[0]) else particle

    total = w + c1 + c2
    if total <= 0:
        raise ValueError("w + c1 + c2 must be positive")
    source_probs = [w / total, c1 / total, c2 / total]
    sources: list[str] = []
    updated: list[int] = []
    for pos in range(dim):
        choice = str(rng.choice(["keep", "pbest", "gbest"], p=source_probs))
        sources.append(choice)
        if choice == "keep":
            updated.append(particle[pos])
        elif choice == "pbest":
            updated.append(pbest[pos])
        else:
            updated.append(leader[pos])
    candidate = tuple(updated)

    if dim == 6:
        disconnected = not is_connected(candidate)
        repaired = repair_connectivity(candidate, rng) if disconnected else candidate
    else:
        disconnected = False
        repaired = candidate

    return {
        "particle_label": f"P{particle_idx}",
        "particle_encoding": list(particle),
        "pbest_encoding": list(pbest),
        "gbest_label": f"P{leader_idx}",
        "gbest_encoding": list(leader),
        "weights": {"w": w, "c1": c1, "c2": c2},
        "source_probs": [round(p, 6) for p in source_probs],
        "coordinate_sources": sources,
        "updated_encoding": list(candidate),
        "was_disconnected": disconnected,
        "final_encoding": list(repaired),
        "repaired": disconnected and (repaired != candidate),
    }


def run_aco_pso_walkthrough(
    *,
    mode: str = "6d",
    seed: int = 0,
    rho: float = 0.2,
    alpha: float = 1.0,
    deposit: float = 1.0,
    w: float = 0.2,
    c1: float = 0.4,
    c2: float = 0.4,
    lookup_csv: Path | None = Path("data/exhaustive_lookup.csv"),
    synthetic: bool = False,
) -> dict[str, Any]:
    if mode not in ("6d", "toy2d"):
        raise ValueError("mode must be '6d' or 'toy2d'")

    rng = np.random.default_rng(seed)
    table = {} if (synthetic or mode == "toy2d") else _load_lookup_table(lookup_csv)
    eval_source = "exhaustive_lookup" if table else ("toy2d_quadratic" if mode == "toy2d" else "deterministic_fallback")

    parents = list(DEFAULT_6D_PARENTS if mode == "6d" else DEFAULT_TOY2D_PARENTS)
    dim = 6 if mode == "6d" else 2

    def eval_fn(x: tuple[int, ...]) -> tuple[float, float]:
        return _eval_6d(x, table) if mode == "6d" else _eval_toy2d(x)

    F = np.asarray([eval_fn(p) for p in parents], dtype=float)
    fronts = fast_non_dominated_sort(F)
    front1 = [int(i) for i in fronts[0]]

    aco = _moaco_step(parents, front1, rng, dim=dim, rho=rho, alpha=alpha, deposit=deposit)
    pso = _mopso_step(parents, F, front1, rng, dim=dim, w=w, c1=c1, c2=c2)

    for step in (aco, pso):
        enc = tuple(step["final_encoding"])
        f1, f2 = eval_fn(enc)
        step["f1"] = f1
        step["f2"] = f2
        if mode == "6d":
            step["index"] = to_index(enc)
            step["canonical_hash"] = canonical_hash(as_arch(enc))

    archive_rows = [
        {
            "label": f"P{i}",
            "encoding": list(parents[i]),
            "f1": float(F[i, 0]),
            "f2": float(F[i, 1]),
            "in_F1": i in front1,
        }
        for i in range(len(parents))
    ]

    return {
        "mode": mode,
        "seed": seed,
        "eval_source": eval_source,
        "archive": archive_rows,
        "moaco": aco,
        "mopso": pso,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="D2c worked MOACO + MOPSO guided-variation walkthrough.")
    parser.add_argument("--mode", choices=("6d", "toy2d"), default="6d")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rho", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--deposit", type=float, default=1.0)
    parser.add_argument("--w", type=float, default=0.2)
    parser.add_argument("--c1", type=float, default=0.4)
    parser.add_argument("--c2", type=float, default=0.4)
    parser.add_argument("--lookup-csv", type=Path, default=Path("data/exhaustive_lookup.csv"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    result = run_aco_pso_walkthrough(
        mode=args.mode,
        seed=args.seed,
        rho=args.rho,
        alpha=args.alpha,
        deposit=args.deposit,
        w=args.w,
        c1=args.c1,
        c2=args.c2,
        lookup_csv=args.lookup_csv,
        synthetic=args.synthetic,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    aco = result["moaco"]
    pso = result["mopso"]
    print(
        f"D2c ACO/PSO walkthrough OK | mode={result['mode']} | eval={result['eval_source']} | "
        f"MOACO={aco['final_encoding']} (f1={aco['f1']:.6f}, f2={aco['f2']:.4f}) | "
        f"MOPSO={pso['final_encoding']} (f1={pso['f1']:.6f}, f2={pso['f2']:.4f})"
    )


if __name__ == "__main__":
    main()
