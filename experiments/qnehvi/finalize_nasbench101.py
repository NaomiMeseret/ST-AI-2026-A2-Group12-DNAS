"""Validate and process a completed real NAS-Bench-101 qNEHVI run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .process_results import process
from .validate_results import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--initial-root", type=Path, required=True)
    parser.add_argument("--exact-front", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait", action="store_true", help="Wait for the runner's completed summary")
    args = parser.parse_args()
    summary = args.root / "summary.json"
    while args.wait:
        if summary.is_file():
            current = json.loads(summary.read_text())
            if len(current.get("runs", [])) == 30:
                break
        if any(json.loads(p.read_text()).get("status") == "failed"
               for p in args.root.glob("seed_*/checkpoint.json")):
            raise RuntimeError("A seed failed. Inspect its checkpoint before resuming.")
        time.sleep(30)
    if not summary.is_file():
        raise FileNotFoundError(f"completed run summary missing: {summary}")
    run_summary = json.loads(summary.read_text())
    if run_summary.get("mode") != "real" or len(run_summary.get("runs", [])) != 30:
        raise ValueError("expected a completed 30-seed real run")
    report = validate(args.root, args.baseline_root, args.initial_root, args.exact_front)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_name("validation.json").write_text(json.dumps(report, indent=2))
    process(args.root, args.output, args.exact_front, args.baseline_root)
    print(f"Validated and processed {report['n_seeds']} seeds to {args.output}")


if __name__ == "__main__":
    main()
