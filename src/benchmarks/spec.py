"""Small benchmark interface for sharing search code across discrete spaces.

Benchmark specs wrap benchmark-local implementations. The NB201 spec delegates
to the existing functions and is intentionally the default so historical
NB201 callers keep the same RNG draw order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class BenchmarkProtocol(Protocol):
    """Functions needed by proposal processing and discrete search methods."""

    name: str
    shape: tuple[int, ...]
    default_pm: float
    class_hash_verified: bool

    @property
    def gene_values(self) -> tuple[tuple[int, ...], ...]: ...

    def is_valid(self, x: Any) -> bool: ...
    def as_arch(self, x: Any) -> Any: ...
    def initial_population(self, rng: np.random.Generator, n: int) -> np.ndarray: ...
    def random_architecture(self, rng: np.random.Generator) -> Any: ...
    def mutate(self, x: Any, rng: np.random.Generator, pm: float, enabled: bool = True) -> Any: ...
    def crossover(self, p1: Any, p2: Any, rng: np.random.Generator, pc: float) -> tuple[Any, Any]: ...
    def repair(self, x: Any, rng: np.random.Generator) -> Any | None: ...
    def is_feasible(self, x: Any) -> bool: ...
    def key(self, x: Any) -> Any: ...
    def representative(self, x: Any) -> Any: ...


@dataclass(frozen=True)
class BenchmarkSpec:
    """Immutable adapter for one benchmark's encoding, operators and evaluator."""

    name: str
    shape: tuple[int, ...]
    is_valid_fn: Callable[[Any], bool]
    as_arch_fn: Callable[[Any], Any]
    initial_population_fn: Callable[[np.random.Generator, int], np.ndarray]
    random_architecture_fn: Callable[[np.random.Generator], Any]
    mutate_fn: Callable[[Any, np.random.Generator, float, bool], Any]
    crossover_fn: Callable[[Any, Any, np.random.Generator, float], tuple[Any, Any]]
    repair_fn: Callable[[Any, np.random.Generator], Any | None]
    is_feasible_fn: Callable[[Any], bool]
    key_fn: Callable[[Any], Any]
    representative_fn: Callable[[Any], Any]
    default_pm: float
    evaluator_factory: Callable[..., Any]
    class_hash_verified: bool = False
    gene_values_fn: Callable[[], tuple[tuple[int, ...], ...]] | None = None
    codec_domains_fn: Callable[[], tuple[tuple[Any, ...], ...]] | None = None
    encode_categories_fn: Callable[[Any], tuple[Any, ...]] | None = None
    decode_categories_fn: Callable[[tuple[Any, ...]], Any] | None = None

    @property
    def n_genes(self) -> int:
        if len(self.shape) != 1:
            raise ValueError("n_genes is defined only for one-dimensional encodings")
        return self.shape[0]

    @property
    def gene_values(self) -> tuple[tuple[int, ...], ...]:
        if self.gene_values_fn is None:
            raise ValueError(f"{self.name} does not define a bit codec")
        values = self.gene_values_fn()
        if len(values) != self.n_genes:
            raise ValueError(f"{self.name} bit codec has {len(values)} genes; expected {self.n_genes}")
        return values

    @property
    def codec_domains(self) -> tuple[tuple[Any, ...], ...]:
        domains = self.gene_values if self.codec_domains_fn is None else self.codec_domains_fn()
        if not domains:
            raise ValueError(f"{self.name} bit codec has no groups")
        return domains

    def encode_bits(self, x: Any) -> np.ndarray:
        arch = self.as_arch(x)
        encoded = []
        categories = arch if self.encode_categories_fn is None else self.encode_categories_fn(arch)
        if len(categories) != len(self.codec_domains):
            raise ValueError(f"{self.name} codec produced the wrong number of categories")
        for value, allowed in zip(categories, self.codec_domains):
            if value not in allowed:
                raise ValueError(f"gene value {value} is not in codec domain {allowed}")
            bits = np.zeros(len(allowed), dtype=np.int8)
            bits[allowed.index(value)] = 1
            encoded.extend(bits)
        return np.asarray(encoded, dtype=np.int8)

    def decode_bits(self, bits: Any) -> Any:
        array = np.asarray(bits)
        expected = sum(map(len, self.codec_domains))
        if array.shape != (expected,) or not np.isfinite(array.astype(float)).all():
            raise ValueError(f"bit codec expects a finite vector of length {expected}")
        categories, cursor = [], 0
        for allowed in self.codec_domains:
            group = array[cursor:cursor + len(allowed)]
            categories.append(allowed[int(np.argmax(group))])
            cursor += len(allowed)
        architecture = (tuple(categories) if self.decode_categories_fn is None else
                        self.decode_categories_fn(tuple(categories)))
        return self.as_arch(architecture)

    def is_valid(self, x: Any) -> bool:
        return self.is_valid_fn(x)

    def as_arch(self, x: Any) -> Any:
        if not self.is_valid(x):
            raise ValueError(f"invalid {self.name} architecture: {x!r}")
        return self.as_arch_fn(x)

    def initial_population(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.initial_population_fn(rng, n)

    def random_architecture(self, rng: np.random.Generator) -> Any:
        return self.random_architecture_fn(rng)

    def mutate(self, x: Any, rng: np.random.Generator, pm: float, enabled: bool = True) -> Any:
        return self.mutate_fn(x, rng, pm, enabled)

    def crossover(self, p1: Any, p2: Any, rng: np.random.Generator, pc: float) -> tuple[Any, Any]:
        return self.crossover_fn(p1, p2, rng, pc)

    def repair(self, x: Any, rng: np.random.Generator) -> Any | None:
        return self.repair_fn(x, rng)

    def is_feasible(self, x: Any) -> bool:
        return self.is_feasible_fn(x)

    def key(self, x: Any) -> Any:
        return self.key_fn(self.as_arch(x))

    def representative(self, x: Any) -> Any:
        return self.representative_fn(self.as_arch(x))


def nb201_spec() -> BenchmarkSpec:
    """Return the NB201 adapter over the unchanged project implementations."""
    from src.hashing import canonical_hash, canonical_representative
    from src.operators import crossover, mutate
    from src.representation import (
        N_EDGES, SPACE_SIZE, as_arch, from_index, initial_population, is_connected,
        is_valid, repair_connectivity,
    )
    from src.benchmark.evaluator import Evaluator

    return BenchmarkSpec(
        name="nasbench201", shape=(N_EDGES,), is_valid_fn=is_valid,
        as_arch_fn=as_arch, initial_population_fn=initial_population,
        random_architecture_fn=lambda rng: from_index(int(rng.integers(SPACE_SIZE))),
        mutate_fn=mutate, crossover_fn=crossover, repair_fn=repair_connectivity,
        is_feasible_fn=is_connected, key_fn=canonical_hash,
        representative_fn=canonical_representative, default_pm=1 / N_EDGES,
        evaluator_factory=Evaluator, class_hash_verified=True,
        gene_values_fn=lambda: tuple(tuple(range(5)) for _ in range(N_EDGES)),
    )


def nb301_spec() -> BenchmarkSpec:
    """Return a spec wrapping the existing NB301 local modules."""
    from src.benchmarks.nasbench301 import (
        N_GENES, as_arch, crossover, initial_population, is_valid, mutate, random_architecture, repair,
        NB301Evaluator,
    )
    from src.benchmarks.nasbench301.encoding import N_CELLS, N_NODES, GENES_PER_CELL, n_inputs

    exact_key = lambda x: tuple(x)

    def codec_domains():
        return tuple(
            domain
            for _cell in range(N_CELLS)
            for node in range(N_NODES)
            for domain in (tuple((a, b) for a in range(n_inputs(node))
                                 for b in range(a + 1, n_inputs(node))), tuple(range(7)), tuple(range(7)))
        )

    def encode_categories(arch):
        categories = []
        for cell in range(N_CELLS):
            for node in range(N_NODES):
                base = cell * GENES_PER_CELL + node * 4
                a, op_a, b, op_b = arch[base:base + 4]
                categories.extend(((int(a), int(b)), int(op_a), int(op_b)))
        return tuple(categories)

    def decode_categories(categories):
        arch, cursor = [], 0
        for _cell in range(N_CELLS):
            for _node in range(N_NODES):
                a, b = categories[cursor]
                op_a, op_b = categories[cursor + 1:cursor + 3]
                arch.extend((a, op_a, b, op_b))
                cursor += 3
        return tuple(arch)

    return BenchmarkSpec(
        name="nasbench301", shape=(N_GENES,), is_valid_fn=is_valid,
        as_arch_fn=as_arch, initial_population_fn=initial_population,
        random_architecture_fn=random_architecture,
        mutate_fn=mutate, crossover_fn=crossover, repair_fn=repair,
        is_feasible_fn=lambda _x: True, key_fn=exact_key,
        representative_fn=lambda x: tuple(x), default_pm=1 / 8,
        evaluator_factory=NB301Evaluator,
        gene_values_fn=lambda: tuple(
            values
            for _cell in range(N_CELLS)
            for node in range(N_NODES)
            for values in (tuple(range(n_inputs(node))), tuple(range(7)),
                           tuple(range(n_inputs(node))), tuple(range(7)))
        ),
        codec_domains_fn=codec_domains,
        encode_categories_fn=encode_categories,
        decode_categories_fn=decode_categories,
    )


def evoxbench_spec() -> BenchmarkSpec:
    """Return a spec wrapping the EvoXBench NATS-size adapter."""
    from src.benchmarks.evoxbench import (
        as_arch, crossover, initial_population, is_valid, mutate, random_architecture, repair, EvoXEvaluator,
    )
    from src.benchmarks.evoxbench.config import N_GENES

    exact_key = lambda x: tuple(x)
    return BenchmarkSpec(
        name="evoxbench", shape=(N_GENES,), is_valid_fn=is_valid,
        as_arch_fn=as_arch, initial_population_fn=initial_population,
        random_architecture_fn=random_architecture,
        mutate_fn=mutate, crossover_fn=crossover, repair_fn=repair,
        is_feasible_fn=lambda _x: True, key_fn=exact_key,
        representative_fn=lambda x: tuple(x), default_pm=1 / N_GENES,
        evaluator_factory=EvoXEvaluator,
        gene_values_fn=lambda: tuple(tuple(range(8)) for _ in range(N_GENES)),
    )
