"""Shared evaluator for the supported NAS-Bench-201 datasets."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from nas_201_api import NASBench201API

from src.benchmark.architecture import arch_to_benchmark_string
from src.benchmark.errors import BenchmarkLookupError, InvalidArchitectureError
from src.representation import Arch, as_arch, is_valid

DATASET = "cifar10-valid"
DATASETS = ("cifar10-valid", "cifar100", "ImageNet16-120")
FIDELITY = "12"
BENCHMARK_FILENAME = "NAS-Bench-201-v1_1-096897.pth"
DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parents[2] / "data" / BENCHMARK_FILENAME


class Evaluator:
    """Evaluate architectures with NAS-Bench-201 and cache successful results.

    ``api`` may be injected for testing. Without it, the API loads the benchmark
    file from ``benchmark_path``. ``n_trials`` raises ``KeyError`` when the
    architecture has not been evaluated successfully.
    """

    def __init__(
        self,
        api: Any | None = None,
        benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
        dataset: str = DATASET,
        cache_enabled: bool = True,
    ) -> None:
        if dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}")
        if not isinstance(cache_enabled, bool):
            raise ValueError("cache_enabled must be a boolean")
        if api is None:
            path = Path(benchmark_path)
            if not path.is_file():
                raise FileNotFoundError(f"NAS-Bench-201 file not found: {path}")
            api = NASBench201API(str(path), verbose=False)

        self._api = api
        self._dataset = dataset
        self._cache_enabled = cache_enabled
        self._cache: dict[Arch, tuple[tuple[float, float], int]] = {}
        self._evaluated: set[Arch] = set()
        self._trials: dict[Arch, int] = {}
        self._n_calls = 0

    @staticmethod
    def _canonical_architecture(x: Any) -> Arch:
        if not is_valid(x):
            raise InvalidArchitectureError(f"invalid architecture: {x!r}")
        return as_arch(x)

    def evaluate(self, x: Arch) -> tuple[float, float]:
        """Return (fractional validation error, FLOPs) for a valid architecture."""
        arch = self._canonical_architecture(x)
        if self._cache_enabled and arch in self._cache:
            return self._cache[arch][0]

        benchmark_string = arch_to_benchmark_string(arch)
        # Count one uncached architecture lookup, including a lookup that fails.
        self._n_calls += 1
        index = self._api.query_index_by_arch(benchmark_string)
        if index == -1:
            raise BenchmarkLookupError(
                f"valid architecture not found in NAS-Bench-201: {benchmark_string}"
            )

        info = self._api.query_meta_info_by_index(index, hp=FIDELITY)
        metrics = info.get_metrics(
            self._dataset,
            "x-valid",
            iepoch=None,
            is_random=False,
        )
        accuracy = float(metrics["accuracy"])
        flops = float(info.get_compute_costs(self._dataset)["flops"])
        n_trials = len(info.get_dataset_seeds(self._dataset))
        objectives = (1.0 - accuracy / 100.0, flops)

        # Only successful lookups count as unique evaluations.
        self._evaluated.add(arch)
        self._trials[arch] = n_trials
        if self._cache_enabled:
            self._cache[arch] = (objectives, n_trials)
        return objectives

    def is_cached(self, x: Arch) -> bool:
        """Return whether a valid architecture has a cached evaluation."""
        if not is_valid(x):
            return False
        return self._cache_enabled and as_arch(x) in self._cache

    @property
    def dataset(self) -> str:
        """Dataset fixed for this evaluator instance."""
        return self._dataset

    @property
    def cache_enabled(self) -> bool:
        """Whether successful evaluation results are cached."""
        return self._cache_enabled

    def n_calls(self) -> int:
        """Return actual benchmark lookups, excluding successful cache hits."""
        return self._n_calls

    def n_unique(self) -> int:
        """Return the number of successfully evaluated distinct architectures."""
        return len(self._evaluated)

    def n_trials(self, x: Arch) -> int:
        """Return the available trial count for a successfully evaluated architecture.

        Raises ``KeyError`` if the valid architecture has not been evaluated.
        """
        arch = self._canonical_architecture(x)
        return self._trials[arch]
