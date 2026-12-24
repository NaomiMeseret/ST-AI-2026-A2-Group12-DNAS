"""Resume a full NAS-Bench-101 run and finalize it in a detached process."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]
CONFIG = "configs/qnehvi/nasbench101/real.json"
BASELINE = "results/nasbench101/20261224T132643Z-499746b3"
INITIAL = "results/processed/qnehvi/initial/nasbench101"
EXACT = "results/nasbench101/exhaustive/20261224T135342Z-71ace395/exact_reference_front.json"


def _status(run_dir, stage, **details):
    path = run_dir / "supervisor_status.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"stage": stage, "pid": os.getpid(),
                                "updated_utc": datetime.now(timezone.utc).isoformat(), **details}, indent=2))
    temp.replace(path)


def supervise(run_dir):
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    with (run_dir / "supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = os.environ.copy()
        env.setdefault("NASBENCH101_PYTHON", str(ROOT / ".venv-nasbench101/bin/python"))
        env.setdefault("PYTHONWARNINGS", "once")
        run = [sys.executable, "-m", "experiments.qnehvi.run", "--config", CONFIG,
               "--resume", "--run-dir", str(run_dir)]
        output = ROOT / "results/processed/qnehvi/nasbench101" / run_dir.name / "summary.json"
        finalize = [sys.executable, "-m", "experiments.qnehvi.finalize_nasbench101", str(run_dir),
                    "--baseline-root", BASELINE, "--initial-root", INITIAL,
                    "--exact-front", EXACT, "--output", str(output)]
        try:
            _status(run_dir, "running")
            subprocess.run(run, cwd=ROOT, env=env, check=True)
            _status(run_dir, "validating_and_processing")
            subprocess.run(finalize, cwd=ROOT, env=env, check=True)
            _status(run_dir, "complete", summary=str(output))
        except BaseException as exc:
            _status(run_dir, "failed", error=f"{type(exc).__name__}: {exc}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--detach", action="store_true")
    mode.add_argument("--supervise", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if args.supervise:
        supervise(run_dir)
        return
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    log_path = run_dir / "supervisor.log"
    with log_path.open("a") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "experiments.qnehvi.supervise_nasbench101", "--supervise", "--run-dir", str(run_dir)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    print(json.dumps({"pid": child.pid, "log": str(log_path), "run_dir": str(run_dir)}))


if __name__ == "__main__":
    main()
