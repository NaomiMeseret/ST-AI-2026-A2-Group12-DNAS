"""Budgeted qNEHVI over discrete architecture pools."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import tempfile
import time

import numpy as np
import torch

from .acquisition import make_qnehvi
from .candidate_selection import score_candidates
from .objective_transform import reference_to_botorch, to_botorch_maximization
from .surrogate import fit_model


def _pareto_mask(values):
    values = np.asarray(values, dtype=float)
    mask = np.ones(len(values), dtype=bool)
    for i, point in enumerate(values):
        mask[i] = not np.any(np.all(values <= point, axis=1) & np.any(values < point, axis=1))
    return mask


def _hypervolume_2d_min(values, bounds, reference):
    normalized = (np.asarray(values, dtype=float) - bounds[0]) / (bounds[1] - bounds[0])
    p = normalized[_pareto_mask(normalized)]
    p = p[np.all(p < np.asarray(reference), axis=1)]
    if not len(p):
        return 0.0
    p = p[np.argsort(p[:, 0])]
    right_x = np.append(p[1:, 0], reference[0])
    return float(np.sum((right_x - p[:, 0]) * (reference[1] - p[:, 1])))


@dataclass(frozen=True)
class QNEHVIConfig:
    seed: int
    budget: int = 1000
    batch_size: int = 1
    candidate_pool_size: int = 512
    reference_point: tuple[float, float] = (1.1, 1.1)
    mc_samples: int = 64
    model_maxiter: int = 100
    candidate_chunk_size: int = 128

    def __post_init__(self):
        for name in ("seed", "budget", "batch_size", "candidate_pool_size", "mc_samples", "model_maxiter", "candidate_chunk_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} has an invalid value")
        if len(self.reference_point) != 2 or not np.isfinite(self.reference_point).all():
            raise ValueError("reference_point must contain two finite values")


@dataclass
class QNEHVIResult:
    observations: list[dict]
    counters: dict
    runtime: dict
    status: str
    checkpoint: str | None
    output: str | None


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _signature(adapter, config, bounds):
    material = {"benchmark": adapter.benchmark, "dataset": adapter.dataset,
                "config": asdict(config), "bounds": np.asarray(bounds).tolist()}
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def _record_digest(record):
    body = {k: record[k] for k in ("key", "architecture", "f1", "f2")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _seal(record):
    result = dict(record)
    result["digest"] = _record_digest(result)
    return result


def _recover_legacy_rng(adapter, config, records, initial_count, counters):
    """Recover the NumPy stream by replaying candidate generation only.

    Legacy checkpoints did not store RNG state. Verify every recorded choice
    belongs to its generated pool and that the proposal counts agree.
    """
    if not 2 <= initial_count <= len(records):
        raise ValueError("invalid legacy initial observation count")
    rng = np.random.default_rng(config.seed)
    keys = {row["key"] for row in records[:initial_count]}
    proposals = duplicates = invalid = 0
    for start in range(initial_count, len(records), config.batch_size):
        batch = records[start:start + config.batch_size]
        eligible, seen = set(), set(keys)
        attempts = 0
        while len(eligible) < min(config.batch_size, config.budget - start) and attempts < 10:
            attempts += 1
            for candidate in adapter.generate_candidates(rng, config.candidate_pool_size):
                proposals += 1
                if not adapter.valid(candidate):
                    invalid += 1
                    continue
                key = adapter.key(candidate)
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                eligible.add(key)
        selected = {row["key"] for row in batch}
        if len(selected) != len(batch) or not selected <= eligible:
            raise ValueError("legacy checkpoint cannot be matched to its generated candidate pools")
        keys.update(selected)
    if (proposals != counters.get("n_proposals") or duplicates != counters.get("n_duplicates")
            or invalid != counters.get("n_invalid")):
        raise ValueError("legacy checkpoint proposal counters do not match replay")
    return rng


def run_qnehvi(adapter, config: QNEHVIConfig, bounds, *, initial_candidates=None,
               initial_objectives=None, initial_n_calls=0, initial_evaluation_seconds=0.0,
               run_dir=None, resume=False,
               execution_metadata=None, legacy_initial_count=None):
    """Run qNEHVI. Supplied initial observations count toward the unique budget.

    Adapter methods are documented by `QNEHVIAdapter`. Checkpoint records contain
    the canonical key, architecture serialization, and both objective values.
    """
    bounds = np.asarray(bounds, dtype=float)
    # Validate bounds using the objective transform before any evaluator call.
    to_botorch_maximization(np.asarray([[*bounds[0]]], dtype=float), bounds)
    if (initial_candidates is None) != (initial_objectives is None):
        raise ValueError("initial candidates and objectives must be supplied together")
    directory = Path(run_dir) if run_dir is not None else None
    checkpoint_path = directory / "checkpoint.json" if directory else None
    output_path = directory / "result.json" if directory else None
    sig = _signature(adapter, config, bounds)
    records: list[dict] = []
    keys: set[str] = set()
    resume_state = None
    if resume:
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise FileNotFoundError("resume requested but checkpoint.json is missing")
        state = json.loads(checkpoint_path.read_text())
        if state.get("signature") != sig or state.get("status") not in {"running", "failed", "complete"}:
            raise ValueError("checkpoint is incompatible or incomplete")
        records = state["records"]
        resume_state = state
        for row in records:
            if row.get("digest") != _record_digest(row):
                raise ValueError("checkpoint record integrity check failed")
            candidate = adapter.deserialize(row["architecture"])
            key = adapter.key(candidate)
            if key != row.get("key") or key in keys or not adapter.valid(candidate):
                raise ValueError("checkpoint contains incompatible, duplicate, or invalid architecture")
            vals = np.asarray([row["f1"], row["f2"]], dtype=float)
            if vals.shape != (2,) or not np.isfinite(vals).all():
                raise ValueError("checkpoint contains invalid objectives")
            keys.add(key)
        if len(records) > config.budget:
            raise ValueError("checkpoint exceeds configured unique-evaluation budget")
    elif initial_candidates is not None:
        initial_objectives = np.asarray(initial_objectives, dtype=float)
        if initial_objectives.shape != (len(initial_candidates), 2):
            raise ValueError("initial objective matrix must have shape (n, 2)")
        if len(initial_candidates) > config.budget:
            raise ValueError("initial observations exceed the unique-evaluation budget")
        if not np.isfinite(initial_objectives).all():
            raise ValueError("initial objectives must be finite")
        for candidate, objective in zip(initial_candidates, initial_objectives):
            if not adapter.valid(candidate):
                raise ValueError("invalid initial candidate")
            key = adapter.key(candidate)
            if key in keys:
                raise ValueError("duplicate initial candidate")
            keys.add(key)
            records.append(_seal({"key": key, "architecture": adapter.serialize(candidate),
                            "f1": float(objective[0]), "f2": float(objective[1])}))

    rng = np.random.default_rng(config.seed)
    if isinstance(initial_n_calls, bool) or not isinstance(initial_n_calls, int) or initial_n_calls < 0:
        raise ValueError("initial_n_calls must be a non-negative integer")
    counters = {"n_calls": initial_n_calls, "n_unique": len(records), "n_cache_hits": 0,
                "n_proposals": 0, "n_duplicates": 0, "n_invalid": 0,
                "n_model_fits": 0, "n_acquisition_evaluations": 0}
    if not np.isfinite(initial_evaluation_seconds) or initial_evaluation_seconds < 0:
        raise ValueError("initial_evaluation_seconds must be finite and non-negative")
    runtime = {"benchmark_evaluation_seconds": float(initial_evaluation_seconds), "surrogate_fit_seconds": 0.0,
               "acquisition_selection_seconds": 0.0, "candidate_generation_seconds": 0.0,
               "total_seconds": float(initial_evaluation_seconds)}
    hypervolume_history = [] if resume_state is None else list(resume_state.get("hypervolume_history", []))
    if resume_state is not None:
        counters.update(resume_state.get("counters", {}))
        runtime.update(resume_state.get("runtime", {}))
        if counters["n_unique"] != len(records):
            raise ValueError("checkpoint unique counter does not match records")
        if "rng_state" in resume_state:
            rng.bit_generator.state = resume_state["rng_state"]
        elif legacy_initial_count is not None:
            rng = _recover_legacy_rng(adapter, config, records, legacy_initial_count, counters)
            runtime["total_seconds"] = max(runtime["total_seconds"], sum(runtime.get(k, 0.0) for k in (
                "benchmark_evaluation_seconds", "surrogate_fit_seconds", "acquisition_selection_seconds",
                "candidate_generation_seconds")))
        else:
            raise ValueError("legacy checkpoint lacks RNG state; provide legacy_initial_count to verify replay")
    previous_total_seconds = float(runtime.get("total_seconds", 0.0))
    start_total = time.perf_counter()

    def save(status, error=None):
        runtime["total_seconds"] = previous_total_seconds + time.perf_counter() - start_total
        if checkpoint_path:
            _atomic_json(checkpoint_path, {"signature": sig, "benchmark": adapter.benchmark,
                "dataset": adapter.dataset, "seed": config.seed, "status": status,
                "records": records, "counters": counters, "runtime": runtime,
                "hypervolume_history": hypervolume_history, "rng_state": rng.bit_generator.state, "error": error})

    if len(records) < 2 and len(records) < config.budget:
        raise ValueError("qNEHVI requires at least two initial observations")
    if not hypervolume_history and records:
        hypervolume_history.append({"n_unique": len(records),
            "hypervolume": _hypervolume_2d_min([[r["f1"], r["f2"]] for r in records], bounds, config.reference_point)})
    save("running")
    try:
        while len(records) < config.budget:
            remaining = config.budget - len(records)
            batch_n = min(config.batch_size, remaining)
            eligible = []
            seen = set(keys)
            gen_start = time.perf_counter()
            attempts = 0
            while len(eligible) < batch_n and attempts < 10:
                pool = adapter.generate_candidates(rng, config.candidate_pool_size)
                attempts += 1
                for candidate in pool:
                    counters["n_proposals"] += 1
                    if not adapter.valid(candidate):
                        counters["n_invalid"] += 1
                        continue
                    key = adapter.key(candidate)
                    if key in seen:
                        counters["n_duplicates"] += 1
                        continue
                    seen.add(key)
                    eligible.append(candidate)
            runtime["candidate_generation_seconds"] += time.perf_counter() - gen_start
            if not eligible:
                raise RuntimeError("candidate pool has no valid unevaluated architecture after 10 attempts")
            feature_array = np.stack([np.asarray(adapter.feature(c), dtype=float) for c in eligible])
            train_x = torch.as_tensor(np.stack([adapter.feature(adapter.deserialize(r["architecture"])) for r in records]), dtype=torch.double)
            train_y = torch.as_tensor(to_botorch_maximization(np.asarray([[r["f1"], r["f2"]] for r in records]), bounds), dtype=torch.double)
            fit_start = time.perf_counter()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed + counters["n_model_fits"])
                model = fit_model(train_x, train_y, maxiter=config.model_maxiter)
            runtime["surrogate_fit_seconds"] += time.perf_counter() - fit_start
            counters["n_model_fits"] += 1
            features = torch.as_tensor(feature_array, dtype=torch.double)
            chosen_positions = []
            acq_start = time.perf_counter()
            for slot in range(batch_n):
                available = [i for i in range(len(eligible)) if i not in chosen_positions]
                if not available:
                    break
                pending = features[chosen_positions] if chosen_positions else None
                acquisition_seed = config.seed + counters["n_acquisition_evaluations"]
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(acquisition_seed)
                    acquisition = make_qnehvi(model, train_x, reference_to_botorch(config.reference_point),
                        seed=acquisition_seed, samples=config.mc_samples, pending=pending)
                scores = score_candidates(acquisition, features[available], chunk_size=config.candidate_chunk_size)
                counters["n_acquisition_evaluations"] += len(available)
                chosen_positions.append(available[int(torch.argmax(scores))])
            runtime["acquisition_selection_seconds"] += time.perf_counter() - acq_start
            for position in chosen_positions:
                candidate = eligible[position]
                key = adapter.key(candidate)
                counters["n_calls"] += 1
                eval_start = time.perf_counter()
                objective = np.asarray(adapter.evaluate(candidate), dtype=float)
                runtime["benchmark_evaluation_seconds"] += time.perf_counter() - eval_start
                if objective.shape != (2,) or not np.isfinite(objective).all():
                    raise ValueError("evaluator must return two finite minimization objectives")
                if np.any(objective < bounds[0] - 1e-10) or np.any(objective > bounds[1] + 1e-10):
                    raise ValueError("evaluator objective lies outside the verified normalization bounds")
                records.append(_seal({"key": key, "architecture": adapter.serialize(candidate),
                                "f1": float(objective[0]), "f2": float(objective[1])}))
                keys.add(key)
                counters["n_unique"] += 1
                hypervolume_history.append({"n_unique": counters["n_unique"],
                    "hypervolume": _hypervolume_2d_min([[r["f1"], r["f2"]] for r in records], bounds, config.reference_point)})
            save("running")
        runtime["total_seconds"] = previous_total_seconds + time.perf_counter() - start_total
        final_mask = _pareto_mask([[r["f1"], r["f2"]] for r in records])
        pareto_front = [row for row, keep in zip(records, final_mask) if keep]
        result = {"benchmark": adapter.benchmark, "dataset": adapter.dataset,
                  "algorithm": "qNEHVI", "seed": config.seed,
                  "objective_definition": ["validation_error", "FLOPs"],
                  "run_metadata": getattr(adapter, "run_metadata", {}),
                  "execution_metadata": {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                                         **(execution_metadata or {})},
                  "config": asdict(config), "normalization_bounds": bounds.tolist(),
                  "reference_point": list(config.reference_point), "status": "complete",
                  "records": records, "pareto_front": pareto_front,
                  "hypervolume_history": hypervolume_history,
                  "counters": counters, "runtime": runtime}
        if output_path:
            _atomic_json(output_path, result)
        save("complete")
        return QNEHVIResult(records, counters, runtime, "complete",
                            str(checkpoint_path) if checkpoint_path else None,
                            str(output_path) if output_path else None)
    except Exception as exc:
        runtime["total_seconds"] = previous_total_seconds + time.perf_counter() - start_total
        save("failed", f"{type(exc).__name__}: {exc}")
        raise
