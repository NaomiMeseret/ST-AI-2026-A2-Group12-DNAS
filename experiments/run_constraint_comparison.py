"""Run one prepared constraint configuration, one seed at a time.

Preflight is the default. Real execution requires explicit policy confirmation.
"""
import argparse
import hashlib
import json
import math
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from experiments.prepare_constraint_comparison import (
    ACTIVE_LEVELS, CONFIG_DIR, DEVICE, STRICT_CONFIG_NAMES, configurations, prepare,
)
from experiments.run_nsga2 import JsonlLogger, git
from src.benchmark.hw_latency import HW_PATH, HWLatency
from src.representation import from_index, make_rngs
from src.runlog import write_evaluation_sidecar


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_config(config, audit):
    """Accept only an unchanged member of the prepared matched comparison."""
    expected = configurations(audit)
    if config not in expected.values():
        raise ValueError("Configuration differs from the fixed comparison settings")


def strict_configurations(audit, config_dir=CONFIG_DIR):
    """Load only the five approved configurations and check matched settings."""
    expected = configurations(audit)
    configs = []
    for name in STRICT_CONFIG_NAMES:
        config = json.loads((Path(config_dir) / name).read_text())
        validate_config(config, audit)
        if (config != expected[name] or config["latency_level"] not in ACTIVE_LEVELS
                or config["seeds"] != list(range(30)) or config["max_unique"] != 1000):
            raise ValueError(f"Invalid strict experiment settings: {name}")
        configs.append(config)
    variable = {"constraint_method", "cdp_enabled", "penalty_weight", "output_dir"}
    shared = [{k: v for k, v in cfg.items() if k not in variable} for cfg in configs]
    if any(cfg != shared[0] for cfg in shared[1:]):
        raise ValueError("Strict configurations have different search settings")
    if len({cfg["output_dir"] for cfg in configs}) != len(configs):
        raise ValueError("Strict configurations must have separate output directories")
    return configs


def prepare_run(config, benchmark, hw_path, benchmark_digest=None):
    if config.get("latency_level", "strict") not in ACTIVE_LEVELS:
        raise ValueError("Relaxed configurations are excluded from the current experiment")
    audit = prepare(hw_path)
    validate_config(config, audit)
    latency = HWLatency(hw_path, dataset="cifar10-valid", device=DEVICE)
    if latency.sha256 != config["latency_sha256"]:
        raise ValueError("HW-NAS-Bench fingerprint mismatch")
    benchmark = Path(benchmark)
    if not benchmark.is_file():
        raise FileNotFoundError(benchmark)
    commit = git("rev-parse", "HEAD")
    if not commit:
        raise RuntimeError("Cannot identify Git revision")
    status = git("status", "--porcelain", "--untracked-files=all", "--", ".",
                 ":(exclude)results/raw/cifar10/constraint_comparison",
                 ":(exclude)results/processed/constraint_comparison")
    if status is None:
        raise RuntimeError("Cannot inspect Git working-tree status")
    provenance = {"config_sha256": config_hash(config),
                  "benchmark_sha256": benchmark_digest or fingerprint(benchmark),
                  "benchmark_file": benchmark.name, "benchmark_version": "NAS-Bench-201 v1.1",
                  "dataset": "cifar10-valid", "fidelity": "12",
                  "latency": latency.metadata(), "commit": commit,
                  "working_tree_dirty": bool(status)}
    return latency, provenance


class SeedOutputError(ValueError):
    def __init__(self, seed, message):
        super().__init__(message)
        self.seed = seed


def plan(config, provenance, seeds=None):
    """Validate every existing artifact before opening any output for writing."""
    out_dir = Path(config["output_dir"])
    todo, skipped = [], []
    for seed in config["seeds"] if seeds is None else seeds:
        path = out_dir / f"seed_{seed:02d}.jsonl"
        manifest = path.with_suffix(".manifest.json")
        sidecar = path.with_name(f"{path.stem}.evals.jsonl")
        expected = dict(provenance, seed=seed)
        if any(p.exists() for p in (path.with_name(path.name + ".part"),
                                    sidecar.with_name(sidecar.name + ".part"),
                                    manifest.with_suffix(".part"))):
            raise SeedOutputError(seed, f"Unfinished temporary output for {path}; inspect before resuming")
        if path.exists() or manifest.exists() or sidecar.exists():
            if not (path.is_file() and manifest.is_file() and sidecar.is_file()):
                raise SeedOutputError(seed, f"Incomplete output for {path}; inspect before resuming")
            try:
                saved = json.loads(manifest.read_text())
            except (OSError, ValueError) as exc:
                raise SeedOutputError(seed, f"Invalid manifest: {manifest}") from exc
            artifacts = saved.pop("artifacts_sha256", None) if isinstance(saved, dict) else None
            if (saved != expected or not _completed(path, config["max_unique"])
                    or not valid_sidecar(path, sidecar, config, seed)):
                raise SeedOutputError(seed, f"Incompatible or incomplete run: {path}")
            if artifacts is not None:
                if artifacts != {"run": fingerprint(path), "evaluations": fingerprint(sidecar)}:
                    raise SeedOutputError(seed, f"Artifact checksum mismatch: {path}")
            else:
                print(f"Warning: legacy run has no artifact checksums: {path}", flush=True)
            skipped.append(seed)
        else:
            todo.append((seed, path, manifest, sidecar, expected))
    return todo, skipped


def run(config, benchmark, hw_path, *, api=None, benchmark_digest=None, prepared=None, event=None):
    if config.get("latency_level", "strict") not in ACTIVE_LEVELS:
        raise ValueError("Relaxed configurations are excluded from the current experiment")
    from nas_201_api import NASBench201API
    from src.benchmark import Evaluator
    from src.search import run_nsga2

    latency, provenance = prepared or prepare_run(config, benchmark, hw_path, benchmark_digest)
    todo, skipped = plan(config, provenance)
    if event:
        for seed in skipped:
            event(seed, "skipped")
    if not todo:
        return api
    if api is None:
        api = NASBench201API(str(benchmark), verbose=False)
    for seed, path, manifest, sidecar, expected in todo:
        if event:
            event(seed, "running")
        logger = None
        complete = False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            # Reserve the seed without truncating an active or interrupted run.
            with partial.open("x"):
                pass
            if any(p.exists() for p in (path, manifest, sidecar)):
                raise SeedOutputError(seed, f"Output appeared while starting {path}")
            logger = JsonlLogger(path)
            evaluator = Evaluator(api=api, dataset="cifar10-valid")
            result = run_nsga2(dict(config, seed=seed), evaluator, make_rngs(seed), logger,
                               latency_fn=latency)
            if result["achieved_unique"] != config["max_unique"] or result["stopped_by"] != "max_unique":
                raise RuntimeError(f"Seed {seed} stopped early: {result['stopped_by']}")
            write_evaluation_sidecar(sidecar, result["history"])
            complete = True
        except BaseException:
            if event:
                event(seed, "failed")
            raise
        finally:
            if logger is not None:
                try:
                    logger.close(complete)
                except BaseException:
                    if event:
                        event(seed, "failed")
                    raise
        try:
            if not _completed(path, config["max_unique"]) or not valid_sidecar(path, sidecar, config, seed):
                raise SeedOutputError(seed, f"New output failed validation: {path}")
            temporary = manifest.with_suffix(".part")
            manifest_data = dict(expected, artifacts_sha256={
                "run": fingerprint(path), "evaluations": fingerprint(sidecar),
            })
            with temporary.open("x") as stream:
                stream.write(json.dumps(manifest_data, indent=2) + "\n")
            temporary.replace(manifest)
        except BaseException:
            if event:
                event(seed, "failed")
            raise
        if event:
            event(seed, "complete")
        print(f"seed {seed:02d}: {result['achieved_unique']} unique", flush=True)
    return api


def _completed(path, budget):
    """Validate the final record and its complete, aligned evaluation histories."""
    try:
        with path.open() as stream:
            last = None
            for line in stream:
                if line.strip():
                    last = json.loads(line)
        if (not isinstance(last, dict) or last.get("achieved_unique") != budget
                or last.get("stopped_by") != "max_unique" or last.get("n_calls") != budget):
            return False
        history, constraints = last["history"], last["constraint_history"]
        indices, f1, f2 = history["index"], history["f1"], history["f2"]
        if not len(indices) == len(f1) == len(f2) == len(constraints) == budget:
            return False
        if len(set(indices)) != budget:
            return False
        for i, a, b, row in zip(indices, f1, f2, constraints):
            from_index(i)
            if (not all(math.isfinite(v) for v in (a, b, row["latency"], row["violation"], row["cv_norm"]))
                    or row["latency"] <= 0 or row["violation"] < 0 or row["cv_norm"] < 0
                    or row["index"] != i or row["f1"] != a or row["f2"] != b
                    or row["feasible"] != (row["violation"] == 0)):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def valid_sidecar(path, sidecar, config, seed):
    """Check the header and every sidecar row against the run history."""
    try:
        with path.open() as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        header, final = records[0], records[-1]
        if header.get("seed") != seed or header.get("config") != dict(config, seed=seed):
            return False
        history = final["history"]
        cap = config.get("latency_cap")
        if cap is not None:
            for row in final["constraint_history"]:
                cv = max(0.0, row["latency"] - cap)
                if not (math.isclose(row["violation"], cv, rel_tol=1e-12, abs_tol=1e-12)
                        and math.isclose(row["cv_norm"], cv / cap, rel_tol=1e-12, abs_tol=1e-12)):
                    return False
        with sidecar.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) != len(history["index"]):
            return False
        return all(row == {"index": i, "encoding": list(from_index(i)), "f1": a, "f2": b}
                   for row, i, a, b in zip(rows, history["index"], history["f1"], history["f2"]))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return False


def run_batch(configs, benchmark, hw_path, digest):
    """Preflight every seed, then record an atomic status snapshot for this invocation."""
    root = Path(configs[0]["output_dir"]).parent
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary_path = root / f"batch_summary_{stamp}_{uuid4().hex}.json"
    entries = {(Path(c["output_dir"]).name, seed):
               {"method": Path(c["output_dir"]).name, "seed": seed, "status": "pending"}
               for c in configs for seed in c["seeds"]}
    summary = {"status": "preflight", "pid": os.getpid(), "host": socket.gethostname(),
               "seeds": list(entries.values()), "error": None}

    def save():
        summary["counts"] = {s: sum(e["status"] == s for e in entries.values())
                             for s in ("completed", "skipped", "failed", "pending", "running")}
        temporary = summary_path.with_suffix(".part")
        with temporary.open("x") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        temporary.replace(summary_path)

    # Reserve a unique summary name without replacing any previous invocation.
    with summary_path.open("x"):
        pass
    save()
    print(f"Batch summary: {summary_path}", flush=True)
    try:
        prepared = []
        errors = []
        for config in configs:
            setup = prepare_run(config, benchmark, hw_path, digest)
            prepared.append(setup)
            method = Path(config["output_dir"]).name
            for seed in config["seeds"]:
                try:
                    _, skipped = plan(config, setup[1], seeds=[seed])
                    if skipped:
                        entries[method, seed]["status"] = "skipped"
                except (OSError, ValueError) as exc:
                    entries[method, seed].update(status="failed", error=str(exc))
                    errors.append(str(exc))
        if errors:
            raise ValueError("Existing outputs need inspection before running: " + "; ".join(errors))
        summary["status"] = "running"
        save()
        api = None
        for config, setup in zip(configs, prepared):
            method = Path(config["output_dir"]).name

            def event(seed, status):
                entries[method, seed]["status"] = "completed" if status == "complete" else status
                save()

            print(f"Method: {method}", flush=True)
            api = run(config, benchmark, hw_path, api=api, prepared=setup, event=event)
        if any(e["status"] not in ("completed", "skipped") for e in entries.values()):
            raise RuntimeError("Batch ended with unfinished seeds")
        summary["status"] = "completed"
    except BaseException as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        save()


def latest_unique(path):
    """Read only unique-evaluation fields, tolerating a partially written last line."""
    count = 0
    try:
        with path.open() as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    value = record.get("n_unique", record.get("achieved_unique"))
                    if type(value) is int and value >= 0:
                        count = value
    except FileNotFoundError:
        pass
    return count


def show_status(root=Path("results/raw/cifar10/constraint_comparison/edgegpu/strict")):
    summaries = sorted(root.glob("batch_summary_*.json"), key=lambda p: p.stat().st_mtime)
    summary = json.loads(summaries[-1].read_text()) if summaries else {}
    states = {(e["method"], e["seed"]): e["status"] for e in summary.get("seeds", [])}
    alive = None
    if summary.get("host") == socket.gethostname() and os.name == "posix":
        try:
            os.kill(summary["pid"], 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except (PermissionError, KeyError):
            pass
    print(f"{'Method':<15} {'Seed':<6} {'Evaluations':<14} Status")
    for name in STRICT_CONFIG_NAMES:
        method = name.removeprefix("strict_").removesuffix(".json")
        for seed in range(30):
            status = states.get((method, seed), "pending")
            final = root / method / f"seed_{seed:02d}.jsonl"
            partial = final.with_name(final.name + ".part")
            if status in ("completed", "skipped"):
                count, label = 1000, "complete"
            elif status == "running":
                count = latest_unique(partial if partial.exists() else final)
                label = "interrupted" if alive is False else "running" if alive else "running/unknown"
            elif status == "failed":
                count, label = latest_unique(partial if partial.exists() else final), "failed"
            elif partial.exists() or final.exists():
                count, label = latest_unique(partial if partial.exists() else final), "unverified"
            else:
                count, label = 0, "not-started"
            print(f"{method:<15} {seed:02d}     {str(count) + '/1000':<14} {label}")


def main():
    parser = argparse.ArgumentParser()
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--config", type=Path)
    selection.add_argument("--strict-batch", action="store_true",
                           help="select the five strict configurations only")
    selection.add_argument("--status", action="store_true", help="show strict batch progress")
    parser.add_argument("--benchmark", type=Path, default=Path("data/NAS-Bench-201-v1_1-096897.pth"))
    parser.add_argument("--hw-benchmark", type=Path, default=HW_PATH)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--confirm-proposed-policy", action="store_true")
    args = parser.parse_args()
    if args.status:
        if args.run:
            parser.error("--status cannot be combined with --run")
        show_status()
        return
    audit = prepare(args.hw_benchmark)
    if args.strict_batch:
        configs = strict_configurations(audit)
    else:
        config = json.loads(args.config.read_text())
        validate_config(config, audit)
        configs = [config]
    if not args.run:
        print(f"{len(configs)} configuration(s) valid. No search started.")
        return
    if not args.confirm_proposed_policy:
        parser.error("--run requires --confirm-proposed-policy after team approval")
    if any(config["latency_level"] not in ACTIVE_LEVELS for config in configs):
        parser.error("Relaxed configurations are excluded from the current experiment")
    digest = fingerprint(args.benchmark)
    if args.strict_batch:
        run_batch(configs, args.benchmark, args.hw_benchmark, digest)
        return
    api = None
    for config in configs:
        print(f"Method: {config['output_dir']}", flush=True)
        api = run(config, args.benchmark, args.hw_benchmark, api=api, benchmark_digest=digest)


if __name__ == "__main__":
    main()
