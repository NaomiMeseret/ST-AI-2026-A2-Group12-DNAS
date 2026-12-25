"""Validate budget, history, identity, objective, and initial-population logs."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.runlog import read_evaluation_history


def _key(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _objectives(history, source):
    if isinstance(history, dict):
        try:
            f1, f2 = history["f1"], history["f2"]
        except KeyError as exc:
            raise ValueError(f"{source}: history is missing objective values") from exc
    elif isinstance(history, list):
        try:
            f1, f2 = [row[1] for row in history], [row[2] for row in history]
        except (IndexError, TypeError) as exc:
            raise ValueError(f"{source}: malformed objective history") from exc
    else:
        raise ValueError(f"{source}: unsupported history format")
    values = np.asarray([f1, f2], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values[0] > 1):
        raise ValueError(f"{source}: objectives must be finite, validation error in [0,1], and FLOPs non-negative")


def verify_file(path: str | Path, budget: int) -> dict:
    source = Path(path)
    records = []
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}: invalid JSON on line {line_number}") from exc
    if len(records) < 2:
        raise ValueError(f"{source}: run log needs a header and final record")
    header, final = records[0], records[-1]
    config = header.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{source}: header has no config object")
    if config.get("max_unique") != budget:
        raise ValueError(f"{source}: config max_unique does not match requested budget {budget}")
    seed = header.get("seed")
    if not isinstance(seed, int) or config.get("seed") != seed:
        raise ValueError(f"{source}: header/config seed mismatch")
    match = re.search(r"seed_(\d+)\.jsonl$", source.name)
    if not match:
        raise ValueError(f"{source}: filename must end in seed_NN.jsonl")
    if int(match.group(1)) != seed:
        raise ValueError(f"{source}: filename seed does not match header seed {seed}")

    required = ("achieved_unique", "n_calls", "total_proposals", "stopped_by")
    if any(name not in final for name in required):
        missing = [name for name in required if name not in final]
        raise ValueError(f"{source}: final record is missing {missing}")
    unique, calls = final["achieved_unique"], final["n_calls"]
    if not isinstance(unique, int) or not isinstance(calls, int) or unique < 0 or calls < unique:
        raise ValueError(f"{source}: invalid unique/call counts")
    if unique > budget or calls > budget:
        raise ValueError(f"{source}: budget exceeded (unique={unique}, calls={calls}, budget={budget})")
    mode = "max_unique" if config.get("cache_enabled", True) else "max_calls"
    target_count = unique if mode == "max_unique" else calls
    if final["stopped_by"] != mode or target_count != budget:
        raise ValueError(f"{source}: incomplete sweep (stopped_by={final['stopped_by']}, {mode}={target_count}, budget={budget})")

    history = read_evaluation_history(source)
    history_length = len(history["index"]) if isinstance(history, dict) else len(history)
    if history_length != calls:
        raise ValueError(f"{source}: history length {history_length} does not equal n_calls {calls}")
    _objectives(history, source)

    archive = final.get("archive")
    if archive is not None:
        if archive.get("budget") != budget:
            raise ValueError(f"{source}: archive budget does not match requested budget")
        unit = config.get("budget_unit")
        expected_mode = {"canonical_class": "class", "encoding": "encoding"}.get(unit)
        if expected_mode is not None and archive.get("mode") != expected_mode:
            raise ValueError(f"{source}: archive mode does not match configured budget unit")
        terms = sum(archive.get(key, 0) for key in
                    ("unique_evaluations", "repeated_proposals", "refused_at_budget",
                     "refused_at_raw_cap", "other_rejections"))
        if archive.get("raw_proposals") != terms:
            raise ValueError(f"{source}: archive proposal identity failed")
        if archive.get("unique_evaluations") != unique:
            raise ValueError(f"{source}: archive unique count differs from final record")
        if archive.get("proxy_calls") != archive.get("benchmark_calls") or archive.get("proxy_calls") != calls:
            raise ValueError(f"{source}: archive and final call counts differ")
        if archive.get("proxy_calls", 0) > budget:
            raise ValueError(f"{source}: archive proxy budget exceeded")
    else:
        initial = header.get("initial_population", [])
        initial_unique = len({_key(row) for row in initial})
        mu = len(initial)
        if initial_unique != mu:
            raise ValueError(f"{source}: initial population contains duplicate identities")
        n_invalid = int(final.get("n_invalid", 0))
        n_duplicates = int(final.get("n_duplicates", 0))
        if "n_rejected_other" in final:
            repair_and_infeasible_rejects = int(final["n_rejected_other"])
        else:
            n_repair_failed = int(final.get("n_repair_failed", 0))
            infeasible_rejects = (0 if config.get("repair_enabled", True)
                                  else int(final.get("n_infeasible", 0)))
            repair_and_infeasible_rejects = n_repair_failed + infeasible_rejects
        rejected = n_invalid + n_duplicates + repair_and_infeasible_rejects
        expected = (unique - initial_unique) + rejected
        if int(final["total_proposals"]) - mu != expected:
            raise ValueError(f"{source}: proposal identity failed ({final['total_proposals']} - {mu} != {expected})")

    return {"path": str(source), "seed": seed, "benchmark": config.get("benchmark"),
            "dataset": config.get("dataset"), "unique": unique, "calls": calls,
            "proposals": final["total_proposals"], "stopped_by": final["stopped_by"],
            "initial_population": header.get("initial_population", [])}


def verify_files(paths, budget: int) -> list[dict]:
    summaries = [verify_file(path, budget) for path in paths]
    populations = {}
    for summary in summaries:
        initial = summary["initial_population"]
        if not initial:
            continue  # Random Search and ZC-Rank have no initial population.
        group = (summary["benchmark"], summary["dataset"], summary["seed"])
        value = _key(initial)
        if group in populations and populations[group] != value:
            raise ValueError(f"initial populations differ across methods for benchmark/dataset/seed {group}")
        populations[group] = value
    return [{key: value for key, value in row.items() if key != "initial_population"}
            for row in summaries]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--budget", required=True, type=int, choices=(100, 1000, 5000))
    args = parser.parse_args(argv)
    print(json.dumps(verify_files(args.logs, args.budget), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
