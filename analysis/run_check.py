"""Check the raw logs of the full run and write results/processed/run_check.txt (owner: Mahi).

    python -m analysis.run_check
Per config (dataset/method): seed files present (0-29 expected), achieved unique
evaluations, benchmark calls, safeguard hits, commit hashes, and problems.
Cache-off runs are budgeted by benchmark calls, so n_calls is checked for them.
"""
import json
from collections import Counter
from pathlib import Path

RAW = Path("results/raw")
OUT = Path("results/processed/run_check.txt")
EXPECTED_SEEDS = set(range(30))
BUDGET = 1000


def read_log(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = records[0]
    final = next((r for r in reversed(records) if "achieved_unique" in r), {})
    return header, final


def check_config(folder: Path):
    files = sorted(f for f in folder.glob("seed_*.jsonl") if not f.name.endswith(".evals.jsonl"))
    sidecars = {f.name for f in folder.glob("seed_*.evals.jsonl")}
    seeds = {int(f.stem.split("_")[1]) for f in files}
    problems, commits, uniq, calls, stops = [], Counter(), [], [], Counter()
    cache_off = "cache_off" in folder.name
    for f in files:
        try:
            header, final = read_log(f)
        except Exception as e:                       # unreadable or empty log
            problems.append(f"{f.name}: unreadable ({type(e).__name__})")
            continue
        commits[header.get("commit")] += 1
        u, c = final.get("achieved_unique"), final.get("n_calls", final.get("achieved_unique"))
        uniq.append(u); calls.append(c); stops[final.get("stopped_by")] += 1
        measured = c if cache_off else u
        if measured is None or measured < BUDGET:
            problems.append(f"{f.name}: budget {BUDGET} not reached ({'calls' if cache_off else 'unique'}={measured}, "
                            f"stopped_by={final.get('stopped_by')})")
        if header.get("seed") != int(f.stem.split("_")[1]):
            problems.append(f"{f.name}: seed in header is {header.get('seed')}")
    missing_side = [f.name for f in files if f.with_name(f.stem + ".evals.jsonl").name not in sidecars]
    if missing_side:
        problems.append(f"missing evaluation sidecars: {missing_side}")
    if seeds != EXPECTED_SEEDS:
        problems.append(f"seeds missing: {sorted(EXPECTED_SEEDS - seeds)}; unexpected: {sorted(seeds - EXPECTED_SEEDS)}")
    if len(commits) > 1:
        problems.append(f"mixed commits: {dict(commits)}")
    known = [x for x in uniq if x is not None]
    line = (f"{len(files):>3} files | unique min/max {min(known) if known else '-'}/{max(known) if known else '-'} | "
            f"calls min/max {min([x for x in calls if x is not None], default='-')}/"
            f"{max([x for x in calls if x is not None], default='-')} | "
            f"safeguard hits {stops.get('safeguard', 0)} | stopped_by {dict(stops)}")
    return line, commits, problems


def main():
    lines, all_commits, n_problems, n_configs = [], Counter(), 0, 0
    for ds in sorted(p for p in RAW.glob("*") if p.is_dir()):
        for folder in sorted(p for p in ds.glob("*") if p.is_dir()):
            n_configs += 1
            line, commits, problems = check_config(folder)
            all_commits.update(commits)
            lines.append(f"{ds.name}/{folder.name}: {line}")
            for p in problems:
                lines.append(f"    PROBLEM: {p}")
            n_problems += len(problems)
    header = [f"configs found: {n_configs} (expected 28) | problems: {n_problems}",
              f"commits across all logs: {dict(all_commits)} (expected exactly one)", ""]
    text = "\n".join(header + lines) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
