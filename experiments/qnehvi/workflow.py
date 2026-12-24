"""Preflight, run, resume, inspect, and process the three qNEHVI handoffs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .run import _adapter, _atomic_json

CONFIGS = {
    "nasbench201": (
        "configs/qnehvi/nasbench201/real_cifar10.json",
        "configs/qnehvi/nasbench201/real_cifar100.json",
        "configs/qnehvi/nasbench201/real_ImageNet16-120.json",
    ),
    "nasbench301": ("configs/qnehvi/nasbench301/real_cifar10.json",),
    "evoxbench": ("configs/qnehvi/evoxbench/real_c10_mop3.json",),
}


def configurations(benchmark):
    configs = [(path, json.loads(Path(path).read_text())) for path in CONFIGS[benchmark]]
    for path, c in configs:
        if (c.get("mode") != "real" or c.get("benchmark") != benchmark
                or c.get("seeds") != list(range(30)) or c.get("budget") != 1000
                or c.get("initial_count") != 40 or c.get("objective_names") != ["validation_error", "FLOPs"]
                or c.get("objective_directions") != ["min", "min"]
                or c.get("reference_point") != [1.1, 1.1]
                or c.get("output_root") != f"results/{benchmark}/qnehvi"):
            raise ValueError(f"Invalid real experiment configuration: {path}")
    return configs


def environment(benchmark):
    env = os.environ.copy()
    if benchmark in ("nasbench301", "evoxbench"):
        name = "nb301" if benchmark == "nasbench301" else "evoxbench"
        variable = "NASBENCH301_PYTHON" if benchmark == "nasbench301" else "EVOXBENCH_PYTHON"
        base = Path(f".venv-{name}")
        default = base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env.setdefault(variable, str(default.resolve()))
    return env


def _writable(path):
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return path.is_dir() and os.access(path, os.W_OK)


def _bounds(path, benchmark, dataset):
    data = json.loads(Path(path).read_text())
    if data.get("dataset") != dataset or (benchmark != "nasbench201" and data.get("benchmark") != benchmark):
        raise ValueError(f"Reference identity mismatch: {path}")
    if benchmark == "nasbench301" and not (data.get("source") and data.get("domain")):
        raise ValueError(f"NAS-Bench-301 reference must document its source and domain: {path}")
    if benchmark == "evoxbench" and data.get("evaluated_encodings") != 32768:
        raise ValueError(f"Incomplete EvoXBench reference: {path}")
    raw = data.get("normalization_bounds") or data.get("normalization", {}).get("bounds")
    if not raw or not data.get("exact_front"):
        raise ValueError(f"Reference needs normalization bounds and exact_front: {path}")
    bounds = np.array([[raw["f1_min"], raw["f2_min"]], [raw["f1_max"], raw["f2_max"]]], dtype=float)
    if not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError(f"Invalid reference bounds: {path}")
    front = np.asarray([[row["f1"], row["f2"]] for row in data["exact_front"]], dtype=float)
    if not np.isfinite(front).all() or np.any(front < bounds[0] - 1e-10) or np.any(front > bounds[1] + 1e-10):
        raise ValueError(f"Front lies outside reference bounds: {path}")
    return bounds


def _set_worker_environment(benchmark):
    env = environment(benchmark)
    for key in ("NASBENCH301_PYTHON", "EVOXBENCH_PYTHON"):
        if key in env:
            os.environ[key] = env[key]


def _prepare_initials(config):
    """Export missing NB201 initial records from the saved NSGA-II histories."""
    from .prepare_initial import export_nb201
    dataset = {"cifar10-valid": "cifar10"}.get(config["dataset"], config["dataset"])
    for seed in config["seeds"]:
        target = Path(config["initial_observations_template"].format(seed=seed, seed02=f"{seed:02d}"))
        if target.is_file():
            continue
        run = Path(f"results/raw/{dataset}/nsga2_repair/seed_{seed:02d}.jsonl")
        sidecar = run.with_name(f"seed_{seed:02d}.evals.jsonl")
        if not run.is_file() or not sidecar.is_file():
            raise FileNotFoundError(f"Missing initial observations and source history: {run}, {sidecar}")
        header = json.loads(run.read_text().splitlines()[0])
        if header.get("dataset") != dataset:
            raise ValueError(f"Initial source dataset mismatch: {run}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            staged = Path(temporary) / "initial.json"
            export_nb201(run, sidecar, staged, seed)
            if not target.exists():
                staged.replace(target)


def preflight(benchmark):
    """Check resources first, then initialize the real adapter and query one sample.

    EvoXBench's finite NATS reference is generated once from validation records.
    No experiment directory is created by this command.
    """
    configs = configurations(benchmark)
    errors, checks = [], []
    env = environment(benchmark)
    if benchmark in ("nasbench301", "evoxbench"):
        var = "NASBENCH301_PYTHON" if benchmark == "nasbench301" else "EVOXBENCH_PYTHON"
        if not Path(env[var]).is_file():
            errors.append(f"Missing worker Python: {env[var]}")
    for path, config in configs:
        if benchmark == "nasbench201":
            try:
                _prepare_initials(config)
            except (OSError, ValueError, KeyError) as exc:
                errors.append(str(exc))
        if not _writable(config["output_root"]):
            errors.append(f"Output directory is not writable: {config['output_root']}")
        if benchmark == "nasbench201" and not Path(config["dataset_path"]).is_file():
            errors.append(f"Missing benchmark: {config['dataset_path']}")
        if benchmark == "nasbench301" and not list(Path(config["model_dir"]).rglob("surrogate_model.model")):
            errors.append(f"Missing NAS-Bench-301 XGBoost members: {config['model_dir']}")
        if benchmark == "evoxbench":
            if not (Path(config["database_path"]) / "db.sqlite3").is_file():
                errors.append(f"Missing database: {config['database_path']}/db.sqlite3")
            if not Path(config["data_path"]).is_dir():
                errors.append(f"Missing EvoXBench data directory: {config['data_path']}")
        ref = Path(config["exact_front_path"])
        if not ref.is_file() and benchmark != "evoxbench":
            errors.append(f"Missing verified exact-front reference: {ref}")
        elif ref.is_file():
            try:
                _bounds(ref, benchmark, config["dataset"])
            except (ValueError, KeyError, OSError) as exc:
                errors.append(str(exc))
        template = config.get("initial_observations_template")
        if template:
            for seed in config["seeds"]:
                initial = Path(template.format(seed=seed, seed02=f"{seed:02d}"))
                if not initial.is_file():
                    errors.append(f"Missing initial observations: {initial}")
    if errors:
        return {"benchmark": benchmark, "status": "blocked", "errors": sorted(set(errors)), "checks": checks}

    _set_worker_environment(benchmark)
    for path, config in configs:
        adapter = evaluator = None
        try:
            adapter, _, evaluator = _adapter(config, False)
            sample = adapter.generate_candidates(np.random.default_rng(0), 1)[0]
            if not adapter.valid(sample):
                raise ValueError("generated invalid sample")
            values = np.asarray(adapter.evaluate(sample), dtype=float)
            if values.shape != (2,) or not np.isfinite(values).all() or not 0 <= values[0] <= 1 or values[1] <= 0:
                raise ValueError("invalid validation error/FLOPs")
            ref = Path(config["exact_front_path"])
            if benchmark == "evoxbench" and not ref.exists():
                _atomic_json(ref, evaluator.reference())
            bounds = _bounds(ref, benchmark, config["dataset"])
            if np.any(values < bounds[0] - 1e-10) or np.any(values > bounds[1] + 1e-10):
                raise ValueError("sample objectives outside reference bounds")
            if config.get("initial_observations_template"):
                from src.algorithms.qnehvi.initialization import load_initial_observations
                for seed in config["seeds"]:
                    initial = config["initial_observations_template"].format(seed=seed, seed02=f"{seed:02d}")
                    candidates, _ = load_initial_observations(initial, adapter, expected_seed=seed, bounds=bounds)
                    if len(candidates) != config["initial_count"]:
                        raise ValueError(f"Expected 40 initial observations: {initial}")
            checks.append({"config": path, "dataset": config["dataset"], "sample_objectives": values.tolist()})
        except Exception as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
        finally:
            if evaluator is not None and hasattr(evaluator, "close"):
                evaluator.close()
    return {"benchmark": benchmark, "status": "ready" if not errors else "blocked", "errors": errors, "checks": checks}


@contextmanager
def _lock(root):
    with (root / "workflow.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            if not stream.read(1):
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _fingerprint(configs):
    h = hashlib.sha256()
    for path, config in configs:
        h.update(Path(path).read_bytes())
        ref = Path(config["exact_front_path"])
        if ref.is_file():
            h.update(ref.read_bytes())
        template = config.get("initial_observations_template")
        if template:
            for seed in config["seeds"]:
                h.update(Path(template.format(seed=seed, seed02=f"{seed:02d}")).read_bytes())
        resource = config.get("dataset_path") or config.get("model_dir") or config.get("database_path")
        if resource:
            p = Path(resource)
            p = p / "db.sqlite3" if config.get("database_path") else p
            if p.is_file():
                stat = p.stat()
                h.update(str((p, stat.st_size, stat.st_mtime_ns)).encode())
            elif p.is_dir():
                for member in sorted(p.rglob("surrogate_model.model")):
                    stat = member.stat()
                    h.update(str((member, stat.st_size, stat.st_mtime_ns)).encode())
    return h.hexdigest()


def latest(benchmark, incomplete=False):
    base = Path(f"results/{benchmark}/qnehvi/real")
    candidates = []
    for path in sorted(base.glob("*")):
        manifest = path / "workflow.json"
        if manifest.is_file():
            state = json.loads(manifest.read_text())
            if not incomplete or state.get("status") != "complete":
                candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No {'incomplete ' if incomplete else ''}workflow under {base}")
    return candidates[-1]


def _process(root, benchmark, configs):
    from .process_results import process
    state = json.loads((root / "workflow.json").read_text())
    if state.get("benchmark") != benchmark:
        raise ValueError("Workflow benchmark mismatch")
    outputs = []
    for _, config in configs:
        dataset = config["dataset"]
        raw = root / dataset.replace("/", "_")
        expected = set(config["seeds"])
        summary = json.loads((raw / "summary.json").read_text())
        if {r["seed"] for r in summary["runs"] if r["status"] == "complete"} != expected:
            raise ValueError(f"Incomplete seed set: {raw}")
        for seed in expected:
            result = json.loads((raw / f"seed_{seed:02d}" / "result.json").read_text())
            if (result["status"] != "complete" or result["benchmark"] != benchmark
                    or result["dataset"] != dataset or result["counters"]["n_unique"] != config["budget"]
                    or len(result["records"]) != config["budget"]):
                raise ValueError(f"Incomplete or incompatible result: {raw}, seed {seed}")
        output = Path(f"results/processed/qnehvi/{benchmark}") / root.name / dataset.replace("/", "_") / "summary.json"
        process(raw, output, config["exact_front_path"])
        outputs.append(str(output))
    return outputs


def execute(benchmark, resume=False, root=None):
    configs = configurations(benchmark)
    check = preflight(benchmark)
    if check["status"] != "ready":
        raise RuntimeError(json.dumps(check, indent=2))
    fingerprint = _fingerprint(configs)
    if resume:
        root = Path(root) if root else latest(benchmark, incomplete=True)
        state = json.loads((root / "workflow.json").read_text())
        if state["benchmark"] != benchmark or state["input_sha256"] != fingerprint or state["status"] == "complete":
            raise ValueError("Workflow is complete or its inputs have changed")
    else:
        if root is not None:
            raise ValueError("A new workflow chooses its own timestamped directory")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        root = Path(f"results/{benchmark}/qnehvi/real") / stamp
        root.mkdir(parents=True, exist_ok=False)
        state = {"benchmark": benchmark, "input_sha256": fingerprint, "started_utc": stamp}
    with _lock(root):
        state.update(status="running", pid=os.getpid(), error=None)
        _atomic_json(root / "workflow.json", state)
        try:
            for path, config in configs:
                dest = root / config["dataset"].replace("/", "_")
                cmd = [sys.executable, "-m", "experiments.qnehvi.run", "--config", path, "--run-dir", str(dest)]
                if resume and dest.exists():
                    cmd.append("--resume")
                subprocess.run(cmd, check=True, env=environment(benchmark))
            state["outputs"] = _process(root, benchmark, configs)
            state["status"] = "complete"
        except BaseException as exc:
            state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                         error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            _atomic_json(root / "workflow.json", state)
    return root


def status(benchmark, root=None):
    root = Path(root) if root else latest(benchmark)
    state = json.loads((root / "workflow.json").read_text())
    if state.get("benchmark") != benchmark:
        raise ValueError("Workflow benchmark mismatch")
    active = False
    try:
        with _lock(root):
            pass
    except (BlockingIOError, OSError):
        active = True
    datasets = {}
    for _, config in configurations(benchmark):
        folder = root / config["dataset"].replace("/", "_")
        counts = {}
        for seed in config["seeds"]:
            result, checkpoint = folder / f"seed_{seed:02d}/result.json", folder / f"seed_{seed:02d}/checkpoint.json"
            source = result if result.is_file() else checkpoint
            if source.is_file():
                data = json.loads(source.read_text())
                counts[str(seed)] = {"unique": data.get("counters", {}).get("n_unique", 0),
                                     "complete": result.is_file() and data.get("status") == "complete"}
            else:
                counts[str(seed)] = {"unique": 0, "complete": False}
        datasets[config["dataset"]] = {"completed_seeds": sum(v["complete"] for v in counts.values()),
            "incomplete_seeds": [int(k) for k, v in counts.items() if not v["complete"]],
            "total_unique": sum(v["unique"] for v in counts.values()), "seeds": counts}
    label = "running" if active else (state["status"] if state["status"] in ("complete", "failed") else "interrupted")
    return {"run_dir": str(root), "status": label, "datasets": datasets,
            "processing_complete": bool(state.get("outputs")) and all(Path(p).is_file() for p in state.get("outputs", []))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "resume", "status", "process"))
    parser.add_argument("benchmark", choices=CONFIGS)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "preflight":
            report = preflight(args.benchmark)
            print(json.dumps(report, indent=2))
            return 0 if report["status"] == "ready" else 1
        if args.action in ("run", "resume"):
            print(execute(args.benchmark, resume=args.action == "resume", root=args.run_dir))
        elif args.action == "status":
            print(json.dumps(status(args.benchmark, args.run_dir), indent=2))
        else:
            root = args.run_dir or latest(args.benchmark)
            with _lock(root):
                outputs = _process(root, args.benchmark, configurations(args.benchmark))
                state = json.loads((root / "workflow.json").read_text())
                state.update(status="complete", outputs=outputs, error=None)
                _atomic_json(root / "workflow.json", state)
                print(json.dumps(outputs, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
