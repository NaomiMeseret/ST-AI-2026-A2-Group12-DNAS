"""Two-objective adapter around EvoXBench C-10/MOP3.

The API contract follows the v1.0.5 package findings recorded in
``docs/evoxbench_setup.md``. The real package and data are loaded lazily;
tests inject a small fake benchmark.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import hashlib
import inspect
import math
import os
from pathlib import Path
import random
import threading
from typing import Any

import numpy as np

from .config import (
    ARCH_CHOICES, BENCHMARK_VERSION, DATASET, DEFAULT_DATA_PATH, DEFAULT_DATABASE_PATH,
    FLOPS_DIVISOR, NORMALIZED_OBJECTIVES, NATS_REPETITIONS, OBJECTIVE_DIRECTIONS, OBJECTIVE_INDICES, OBJECTIVE_NAMES,
    OFFICIAL_FLOPS_UNIT, PROJECT_FLOPS_UNIT,
    RAW_OBJECTIVE_NAMES, TASK_NAME, TRUE_EVAL,
)
from .decoding import decode
from .encoding import Arch, as_arch
from .validity import is_valid


class EvoXBenchError(RuntimeError):
    """The official benchmark returned unusable values or could not be loaded."""


_QUERY_RNG_LOCK = threading.RLock()


def seed_for(seed_base: int, arch: tuple[int, ...], trial: int = 0) -> int:
    """Return a stable seed for one validation-repeat sample."""
    payload = f"{int(seed_base)}:{','.join(map(str, arch))}:{int(trial)}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _load_factory(factory_spec: str):
    module_name, sep, attr_name = factory_spec.partition(":")
    if not sep:
        module_name, sep, attr_name = factory_spec.rpartition(".")
    if not module_name or not attr_name:
        raise ValueError("factory must be 'module:attribute'")
    return getattr(importlib.import_module(module_name), attr_name)


def load_official_benchmark(
    database_path: str | Path = DEFAULT_DATABASE_PATH,
    data_path: str | Path = DEFAULT_DATA_PATH,
    *, factory_spec: str | None = None,
):
    """Configure EvoXBench and construct C-10/MOP3 lazily.

    The v1.0.5 C-10/MOP3 factory is `evoxbench.test_suites.c10mop(3)`.
    """
    try:
        from evoxbench.database.init import config as configure_evoxbench
    except ImportError as exc:
        raise ImportError("Install requirements-evoxbench.txt in the separate EvoXBench environment") from exc
    db = Path(database_path).resolve()
    data = Path(data_path).resolve()
    if not db.exists() or not data.exists():
        raise FileNotFoundError(f"EvoXBench resources not found: database={db}, data={data}")
    configure_evoxbench(str(db), str(data))
    target = factory_spec or os.environ.get("EVOXBENCH_FACTORY", "evoxbench.test_suites:c10mop")
    try:
        factory = _load_factory(target)
        parameters = inspect.signature(factory).parameters
        if "normalized_objectives" in parameters:
            return factory(3, normalized_objectives=False)
        return factory(3)
    except Exception as exc:
        raise EvoXBenchError(
            f"Could not construct C-10/MOP3 using {target!r}; verify the v1.0.5 package factory path"
        ) from exc


class EvoXEvaluator:
    """Return `(validation_error, flops)` while retaining all three raw objectives."""

    def __init__(self, benchmark=None, *, database_path=DEFAULT_DATABASE_PATH,
                 data_path=DEFAULT_DATA_PATH, cache_enabled: bool = True,
                 true_eval: bool = TRUE_EVAL, flops_divisor: float = FLOPS_DIVISOR,
                 n_average: int = 1, seed_base: int = 0, allow_true_eval: bool = False,
                 normalized_objectives: bool = NORMALIZED_OBJECTIVES) -> None:
        if not isinstance(cache_enabled, bool) or not isinstance(true_eval, bool):
            raise ValueError("cache_enabled and true_eval must be booleans")
        if not isinstance(allow_true_eval, bool) or not isinstance(normalized_objectives, bool):
            raise ValueError("allow_true_eval and normalized_objectives must be booleans")
        if true_eval and not allow_true_eval:
            raise ValueError("true_eval=True selects test accuracy and is forbidden for search")
        if normalized_objectives:
            raise ValueError("normalized_objectives=True is not supported; use raw C-10/MOP3 values")
        if isinstance(n_average, bool) or not isinstance(n_average, int) or n_average < 1:
            raise ValueError("n_average must be a positive integer")
        if isinstance(seed_base, bool) or not isinstance(seed_base, int) or seed_base < 0:
            raise ValueError("seed_base must be a non-negative integer")
        if not math.isfinite(float(flops_divisor)) or float(flops_divisor) <= 0:
            raise ValueError("flops_divisor must be finite and positive")
        self._benchmark = benchmark if benchmark is not None else load_official_benchmark(database_path, data_path)
        self._database_path = str(Path(database_path).resolve())
        self._data_path = str(Path(data_path).resolve())
        self._cache_enabled = cache_enabled
        self._true_eval = true_eval
        self._flops_divisor = float(flops_divisor)
        self._n_average = n_average
        self._seed_base = seed_base
        self._cache: dict[Arch, tuple[float, float]] = {}
        self._objectives: dict[Arch, tuple[float, float]] = {}
        self._raw: dict[Arch, tuple[float, float, float]] = {}
        self._evaluated: set[Arch] = set()
        self._n_calls = 0
        self.n_backend_queries = 0
        self._validation_error_scale: str | None = None
        self._query_seeds: dict[Arch, list[int]] = {}
        self._query_counts: dict[Arch, int] = {}
        try:
            self._package_version = importlib.metadata.version("evoxbench")
        except importlib.metadata.PackageNotFoundError:
            self._package_version = BENCHMARK_VERSION

    def _query(self, arch: Arch, trial: int) -> tuple[float, float, float]:
        # C-10/MOP3 accepts categorical indices rather than channel widths.
        method = getattr(self._benchmark, "evaluate", None)
        if not callable(method):
            raise EvoXBenchError("benchmark object has no callable evaluate method")
        values = np.asarray([arch], dtype=np.int64)
        parameters = inspect.signature(method).parameters
        accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
        kwargs = {}
        if "true_eval" in parameters or accepts_kwargs:
            kwargs["true_eval"] = self._true_eval
        if "normalized_objectives" in parameters or accepts_kwargs:
            kwargs["normalized_objectives"] = False
        seed = seed_for(self._seed_base, arch, trial)
        # The false path picks one validation repeat at random. Repeating it
        # under stable seeds gives a deterministic sample mean. Preserve the
        # optimizer's global Python/NumPy RNG states around every backend call.
        with _QUERY_RNG_LOCK:
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            try:
                random.seed(seed)
                np.random.seed(seed)
                self.n_backend_queries += 1
                result = method(values, **kwargs)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
        if isinstance(result, dict):
            result = result.get("F", result.get("objectives"))
        array = np.asarray(result, dtype=float)
        if array.shape == (1, 3):
            array = array[0]
        if array.shape != (3,) or not np.isfinite(array).all():
            raise EvoXBenchError(f"expected one finite three-objective result, got shape {array.shape}")
        if not 1.0 < array[OBJECTIVE_INDICES[0]] <= 100.0:
            raise EvoXBenchError("prediction error appears normalised or fractional; expected percent with normalized_objectives=False")
        return tuple(float(v) for v in array)  # type: ignore[return-value]

    @staticmethod
    def _canonical(x: Any) -> Arch:
        if not is_valid(x):
            raise ValueError(f"invalid EvoXBench NATS-size encoding: {x!r}")
        return as_arch(x)

    def evaluate(self, x) -> tuple[float, float]:
        arch = self._canonical(x)
        if self._cache_enabled and arch in self._cache:
            return self._cache[arch]
        self._n_calls += 1
        raw_runs = [self._query(arch, trial) for trial in range(self._n_average)]
        self._query_seeds[arch] = [seed_for(self._seed_base, arch, trial)
                                   for trial in range(self._n_average)]
        self._query_counts[arch] = len(raw_runs)
        raw = tuple(float(v) for v in np.mean(np.asarray(raw_runs, dtype=float), axis=0))
        validation_error = raw[OBJECTIVE_INDICES[0]] / 100.0
        self._validation_error_scale = "percent"
        if not math.isfinite(validation_error) or not 0.0 <= validation_error <= 1.0:
            raise EvoXBenchError(f"validation error is outside the supported 0..1 scale: {validation_error}")
        flops = raw[OBJECTIVE_INDICES[1]] / self._flops_divisor
        if not math.isfinite(flops) or flops <= 0.0:
            raise EvoXBenchError(f"FLOPs must be finite and positive, got {flops}")
        objectives = (float(validation_error), float(flops))
        self._raw[arch] = raw
        self._objectives[arch] = objectives
        self._evaluated.add(arch)
        if self._cache_enabled:
            self._cache[arch] = objectives
        return objectives

    def info(self, x) -> dict[str, Any]:
        arch = self._canonical(x)
        if arch not in self._raw:
            raise KeyError(f"architecture has not been evaluated: {arch}")
        raw = self._raw[arch]
        return {
            "benchmark": "EvoXBench", "benchmark_version": self._package_version,
            "task": TASK_NAME, "dataset": DATASET,
            "encoding_indices": list(arch), "decoded_channel_widths": list(decode(arch)),
            "raw_objectives": dict(zip(RAW_OBJECTIVE_NAMES, raw)),
            "raw_objective_values": list(raw),
            "raw_objective_order": list(RAW_OBJECTIVE_NAMES),
            "objectives": dict(zip(OBJECTIVE_NAMES, self._objectives[arch])),
            "prediction_error_source": "C-10/MOP3 validation split; mean of architecture-seeded repeat samples",
            "true_eval": self._true_eval,
            "normalized_objectives": NORMALIZED_OBJECTIVES,
            "validation_repeat_seeds": self._query_seeds[arch],
            "validation_repeat_samples": self._query_counts[arch],
            "seed_base": self._seed_base,
            "nats_database_repetitions": NATS_REPETITIONS,
            "validation_error_unit": "percent", "parameters_unit": "millions",
            "official_flops_unit": OFFICIAL_FLOPS_UNIT, "flops_unit": PROJECT_FLOPS_UNIT,
            "flops_divisor": self._flops_divisor,
            "validation_error_scale_observed": self._validation_error_scale,
            "database_path": self._database_path, "data_path": self._data_path,
        }

    @property
    def run_metadata(self) -> dict[str, Any]:
        return {
            "benchmark": "EvoXBench", "benchmark_version": self._package_version,
            "task": TASK_NAME, "dataset": DATASET, "search_space": "NATS size via c10mop(3)",
            "search_space_dimension": 5, "search_space_size": 32768,
            "objectives": list(OBJECTIVE_NAMES), "objective_directions": list(OBJECTIVE_DIRECTIONS),
            "official_raw_objectives": list(RAW_OBJECTIVE_NAMES),
            "official_objective_indices": list(OBJECTIVE_INDICES),
            "validation_error_definition": "f^e, prediction error on validation split",
            "validation_error_unit": "percent", "parameters_unit": "millions",
            "official_flops_unit": OFFICIAL_FLOPS_UNIT, "flops_unit": PROJECT_FLOPS_UNIT,
            "flops_divisor": self._flops_divisor,
            "validation_error_scale_observed": self._validation_error_scale,
            "true_eval": self._true_eval,
            "normalized_objectives": NORMALIZED_OBJECTIVES,
            "n_average": self._n_average,
            "seed_base": self._seed_base,
            "cache_enabled": self._cache_enabled,
            "database_path": self._database_path, "data_path": self._data_path,
            "encoding_channel_choices": list(ARCH_CHOICES),
            "encoding_package_mapping": "five categorical indices in 0..7",
        }

    def is_cached(self, x) -> bool:
        return is_valid(x) and self._cache_enabled and as_arch(x) in self._cache

    @property
    def cache_enabled(self) -> bool:
        return self._cache_enabled

    def n_calls(self) -> int:
        return self._n_calls

    def n_unique(self) -> int:
        return len(self._evaluated)

    def n_trials(self, x) -> int:
        arch = self._canonical(x)
        if arch not in self._evaluated:
            raise KeyError(arch)
        return self._query_counts[arch]

    def reset_run_state(self) -> None:
        """Clear per-run cache and counters while retaining the suite object."""
        self._cache.clear()
        self._objectives.clear()
        self._raw.clear()
        self._evaluated.clear()
        self._query_seeds.clear()
        self._query_counts.clear()
        self._n_calls = 0
        self.n_backend_queries = 0
        self._validation_error_scale = None
