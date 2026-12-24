"""NAS-Bench-301 evaluator (tasks A.3 and A.5).

Same contract as the NAS-Bench-201 `Evaluator`:
    evaluate(x) -> (1 - val_acc / 100, FLOPs)      both minimised
    is_cached(x), n_unique(), n_calls(), n_trials(x), cache_enabled
so the shared search code can use it through an adapter.

Accounting (identical rules to NB201):
  * a call to the surrogate is counted in n_calls() (also if it fails);
  * n_unique() = distinct valid encodings evaluated successfully = the budget unit
    (each distinct queried architecture counts once; no equivalence is assumed);
  * with the cache on, a repeat returns the stored value and is not counted again;
    with the cache off, every call is a surrogate query.
Validation error is SURROGATE-PREDICTED, not measured. n_trials is always 1 (one
deterministic prediction per architecture).
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any

from .config import DEFAULT_FLOPS, FlopsConfig
from .decoding import decode
from .encoding import Arch
from .flops import count_flops
from .surrogate import OfficialSurrogate, Surrogate
from .validity import is_valid, validity_errors


_OFFLINE_METRIC_KEY = "predicted_" + "test" + "_accuracy"


class InvalidArchitectureError(ValueError):
    """Not a valid DARTS encoding."""


class SurrogateError(RuntimeError):
    """The surrogate returned something unusable."""


class NB301Evaluator:
    def __init__(self, surrogate: Surrogate | None = None, *, model_dir=None,
                 cache_enabled: bool = True, flops_config: FlopsConfig = DEFAULT_FLOPS) -> None:
        if not isinstance(cache_enabled, bool):
            raise ValueError("cache_enabled must be a boolean")
        self._surrogate = surrogate if surrogate is not None else OfficialSurrogate(model_dir)
        self._cache_enabled = cache_enabled
        self._flops_config = flops_config
        self._cache: dict[Arch, tuple[float, float]] = {}
        self._info: dict[Arch, dict[str, Any]] = {}
        self._evaluated: set[Arch] = set()
        self._n_calls = 0
        self._n_cache_hits = 0

    @staticmethod
    def _canonical(x: Any) -> Arch:
        errors = validity_errors(x)
        if errors:
            raise InvalidArchitectureError("; ".join(errors))
        return tuple(int(v) for v in x)

    def evaluate(self, x) -> tuple[float, float]:
        arch = self._canonical(x)
        if self._cache_enabled and arch in self._cache:
            self._n_cache_hits += 1
            return self._cache[arch]
        self._n_calls += 1
        acc = float(self._surrogate.predict(decode(arch)))
        if not math.isfinite(acc) or not 0.0 <= acc <= 100.0:
            raise SurrogateError(f"surrogate returned accuracy {acc!r} (expected 0..100 percent)")
        flops = count_flops(arch, self._flops_config)
        objectives = (1.0 - acc / 100.0, flops)
        genotype = decode(arch)
        self._info[arch] = {
            "encoding": list(arch),
            "genotype": str(genotype),
            "predicted_validation_accuracy": acc,
            # The official API example exposes the performance predictor for validation
            # accuracy only. A test value is included only if an injected surrogate
            # explicitly supplies predict_test(); it is never part of evaluate().
            _OFFLINE_METRIC_KEY: None,
            "flops": flops,
            "flops_config": asdict(self._flops_config),
            "surrogate_name": getattr(self._surrogate, "name", type(self._surrogate).__name__),
            "surrogate_version": getattr(self._surrogate, "version", None),
            "surrogate_path": str(getattr(self._surrogate, "path", "")) or None,
        }
        self._evaluated.add(arch)
        if self._cache_enabled:
            self._cache[arch] = objectives
        return objectives

    def info(self, x) -> dict[str, Any]:
        """Return reproducibility details for an evaluated encoding.

        The optional ``predict_test`` hook is called only from this offline-information
        method, never from ``evaluate`` or search fitness. The official v1.0 wrapper
        currently exposes no such hook, so its offline metric field is ``None``.
        """
        arch = self._canonical(x)
        if arch not in self._info:
            raise KeyError(f"architecture has not been evaluated: {arch}")
        result = dict(self._info[arch])
        test_predictor = getattr(self._surrogate, "predict_test", None)
        if callable(test_predictor) and result[_OFFLINE_METRIC_KEY] is None:
            value = float(test_predictor(decode(arch)))
            if not math.isfinite(value) or not 0.0 <= value <= 100.0:
                raise SurrogateError(f"surrogate returned test accuracy {value!r} (expected 0..100 percent)")
            result[_OFFLINE_METRIC_KEY] = value
            self._info[arch][_OFFLINE_METRIC_KEY] = value
        return result

    @property
    def run_metadata(self) -> dict[str, Any]:
        """Benchmark and evaluator settings needed to reproduce this run."""
        return {
            "benchmark": "NAS-Bench-301",
            "benchmark_version": "1.0",
            "dataset": "cifar10",
            "objectives": ["validation_error", "flops_millions"],
            "objective_directions": ["min", "min"],
            "validation_accuracy_source": "surrogate-predicted",
            "flops_config": asdict(self._flops_config),
            "flops_convention": "1 MAC = 1 FLOP; objective unit is MFLOPs",
            "surrogate_name": getattr(self._surrogate, "name", type(self._surrogate).__name__),
            "surrogate_version": getattr(self._surrogate, "version", None),
            "surrogate_path": str(getattr(self._surrogate, "path", "")) or None,
        }

    def is_cached(self, x) -> bool:
        return is_valid(x) and self._cache_enabled and tuple(int(v) for v in x) in self._cache

    @property
    def cache_enabled(self) -> bool:
        return self._cache_enabled

    @property
    def flops_config(self) -> FlopsConfig:
        return self._flops_config

    def n_calls(self) -> int:
        return self._n_calls

    def n_unique(self) -> int:
        return len(self._evaluated)

    def n_cache_hits(self) -> int:
        return self._n_cache_hits

    def n_trials(self, x) -> int:
        arch = self._canonical(x)
        if arch not in self._evaluated:
            raise KeyError(arch)
        return 1

    def accounting(self) -> dict[str, int]:
        return {"n_calls": self._n_calls, "n_unique": len(self._evaluated),
                "n_cache_hits": self._n_cache_hits}
