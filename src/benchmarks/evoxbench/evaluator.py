"""Two-objective adapter around EvoXBench C-10/MOP3.

The official API call is intentionally lazy. Its import path, batch layout and
`true_eval` semantics are marked [verify] because the v1.0.5 package/data are not
installed in this environment. Tests inject a small fake benchmark.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    ARCH_CHOICES, BENCHMARK_VERSION, DATASET, DEFAULT_DATA_PATH, DEFAULT_DATABASE_PATH,
    FLOPS_DIVISOR, NATS_REPETITIONS, OBJECTIVE_DIRECTIONS, OBJECTIVE_INDICES, OBJECTIVE_NAMES,
    OFFICIAL_FLOPS_UNIT, PROJECT_FLOPS_UNIT,
    RAW_OBJECTIVE_NAMES, TASK_NAME, TRUE_EVAL,
)
from .decoding import decode
from .encoding import Arch, as_arch
from .validity import is_valid


class EvoXBenchError(RuntimeError):
    """The official benchmark returned unusable values or could not be loaded."""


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

    [verify] The default import `evoxbench.test_suites:C10MOP3` is a proposed
    v1.0.5 factory path. Mahi should confirm it from the installed package and
    override with `EVOXBENCH_FACTORY=module:attribute` if the release differs.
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
    target = factory_spec or os.environ.get("EVOXBENCH_FACTORY", "evoxbench.test_suites:C10MOP3")
    try:
        factory = _load_factory(target)
        return factory()
    except Exception as exc:
        raise EvoXBenchError(
            f"Could not construct C-10/MOP3 using {target!r}; verify the v1.0.5 package factory path"
        ) from exc


class EvoXEvaluator:
    """Return `(validation_error, flops)` while retaining all three raw objectives."""

    def __init__(self, benchmark=None, *, database_path=DEFAULT_DATABASE_PATH,
                 data_path=DEFAULT_DATA_PATH, cache_enabled: bool = True,
                 true_eval: bool = TRUE_EVAL, flops_divisor: float = FLOPS_DIVISOR) -> None:
        if not isinstance(cache_enabled, bool) or not isinstance(true_eval, bool):
            raise ValueError("cache_enabled and true_eval must be booleans")
        if not math.isfinite(float(flops_divisor)) or float(flops_divisor) <= 0:
            raise ValueError("flops_divisor must be finite and positive")
        self._benchmark = benchmark if benchmark is not None else load_official_benchmark(database_path, data_path)
        self._database_path = str(Path(database_path).resolve())
        self._data_path = str(Path(data_path).resolve())
        self._cache_enabled = cache_enabled
        self._true_eval = true_eval
        self._flops_divisor = float(flops_divisor)
        self._cache: dict[Arch, tuple[float, float]] = {}
        self._objectives: dict[Arch, tuple[float, float]] = {}
        self._raw: dict[Arch, tuple[float, float, float]] = {}
        self._evaluated: set[Arch] = set()
        self._n_calls = 0
        self._validation_error_scale: str | None = None
        try:
            self._package_version = importlib.metadata.version("evoxbench")
        except importlib.metadata.PackageNotFoundError:
            self._package_version = BENCHMARK_VERSION

    def _query(self, arch: Arch) -> tuple[float, float, float]:
        # [verify] EvoXBench's C-10/MOP3 API is batch-oriented and accepts
        # `evaluate(X, true_eval=...)`; the 2-D one-row payload follows common
        # EvoXBench/Pymoo problem conventions but must be checked against v1.0.5.
        method = getattr(self._benchmark, "evaluate", None)
        if not callable(method):
            raise EvoXBenchError("benchmark object has no callable evaluate method")
        values = np.asarray([decode(arch)], dtype=np.int64)
        parameters = inspect.signature(method).parameters
        if "true_eval" not in parameters:
            raise EvoXBenchError("[verify] official evaluate() true_eval parameter is absent or named differently")
        result = method(values, true_eval=self._true_eval)
        if isinstance(result, dict):
            result = result.get("F", result.get("objectives"))
        array = np.asarray(result, dtype=float)
        if array.shape == (1, 3):
            array = array[0]
        if array.shape != (3,) or not np.isfinite(array).all():
            raise EvoXBenchError(f"expected one finite three-objective result, got shape {array.shape}")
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
        raw = self._query(arch)  # failed backend queries count as calls, not unique successes
        validation_error = raw[OBJECTIVE_INDICES[0]]
        if self._validation_error_scale is None:
            # [verify] EvoXBench may expose f^e as a fraction or percentage.
            # CIFAR-10 validation error in percent is >1; fractional error is <=1.
            self._validation_error_scale = "percent" if validation_error > 1.0 else "fraction"
        if self._validation_error_scale == "percent":
            validation_error /= 100.0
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
            "prediction_error_source": "NATS exhaustive database, validation split; [verify] runtime mode",
            "true_eval": self._true_eval,
            "nats_database_repetitions": NATS_REPETITIONS,
            "validation_error_unit": "[verify]", "parameters_unit": "[verify]",
            "official_flops_unit": OFFICIAL_FLOPS_UNIT, "flops_unit": PROJECT_FLOPS_UNIT,
            "flops_divisor": self._flops_divisor,
            "validation_error_scale_observed": self._validation_error_scale,
            "database_path": self._database_path, "data_path": self._data_path,
        }

    @property
    def run_metadata(self) -> dict[str, Any]:
        return {
            "benchmark": "EvoXBench", "benchmark_version": self._package_version,
            "task": TASK_NAME, "dataset": DATASET, "search_space": "NATS size [verify]",
            "search_space_dimension": 5, "search_space_size": 32768,
            "objectives": list(OBJECTIVE_NAMES), "objective_directions": list(OBJECTIVE_DIRECTIONS),
            "official_raw_objectives": list(RAW_OBJECTIVE_NAMES),
            "official_objective_indices": list(OBJECTIVE_INDICES),
            "validation_error_definition": "f^e, prediction error on validation split",
            "validation_error_unit": "[verify]", "parameters_unit": "[verify]",
            "official_flops_unit": OFFICIAL_FLOPS_UNIT, "flops_unit": PROJECT_FLOPS_UNIT,
            "flops_divisor": self._flops_divisor,
            "validation_error_scale_observed": self._validation_error_scale,
            "true_eval": self._true_eval,
            "cache_enabled": self._cache_enabled,
            "database_path": self._database_path, "data_path": self._data_path,
            "encoding_channel_choices": list(ARCH_CHOICES),
            "encoding_package_mapping": "[verify against EvoXBench 1.0.5]",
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
        return NATS_REPETITIONS
