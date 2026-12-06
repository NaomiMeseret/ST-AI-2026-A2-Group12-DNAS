"""Operator-check script for NAS-Bench-201 discrete NSGA-II representation and operators."""
from __future__ import annotations

import argparse
import copy
import sys
from dataclasses import dataclass

import numpy as np

from src.operators import crossover, mutate
from src.representation import (
    N_EDGES,
    N_OPS,
    SPACE_SIZE,
    Arch,
    initial_population,
    is_valid,
    make_rngs,
    population_hash,
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str


def _random_arch(rng: np.random.Generator) -> Arch:
    vals = [int(v) for v in rng.integers(0, N_OPS, size=N_EDGES)]
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


def check_initialization(seeds: list[int], pop_size: int = 40) -> CheckResult:
    """Verify valid, unique initial populations and identical hashes across matching seeds."""
    if not (0 < pop_size <= SPACE_SIZE):
        return CheckResult(
            "initialization_and_seed_matching",
            False,
            f"invalid pop_size={pop_size} for space_size={SPACE_SIZE}",
        )

    mismatches: list[int] = []
    invalid_or_dup_seeds: list[int] = []

    for seed in seeds:
        rng_main = make_rngs(seed)
        rng_mut_off = make_rngs(seed)

        pop_main = initial_population(rng_main.init, n=pop_size)
        pop_mut_off = initial_population(rng_mut_off.init, n=pop_size)

        if pop_main.shape != (pop_size, N_EDGES) or pop_main.dtype != np.int64:
            invalid_or_dup_seeds.append(seed)
            continue

        rows = [tuple(int(v) for v in row) for row in pop_main]
        if not all(is_valid(row) for row in rows) or len(set(rows)) != pop_size:
            invalid_or_dup_seeds.append(seed)

        if population_hash(pop_main) != population_hash(pop_mut_off):
            mismatches.append(seed)

    passed = not invalid_or_dup_seeds and not mismatches
    details = (
        f"checked {len(seeds)} seeds (pop_size={pop_size}, space={SPACE_SIZE}); "
        f"invalid/duplicate_seeds={invalid_or_dup_seeds}, "
        f"hash_mismatches={mismatches}"
    )
    return CheckResult("initialization_and_seed_matching", passed, details)


def check_crossover(
    seed: int = 42,
    n_trials: int = 2000,
    pc: float = 0.9,
    tol: float = 0.05,
) -> CheckResult:
    """Verify crossover Arch validity, parent-allele inheritance, trigger rate, and swaps."""
    rng = make_rngs(seed).variation

    invalid_children = 0
    bad_alleles = 0
    incorrect_outputs = 0
    triggered_count = 0

    for _ in range(n_trials):
        p1 = _random_arch(rng)
        p2 = _random_arch(rng)

        shadow = np.random.default_rng()
        shadow.bit_generator.state = copy.deepcopy(rng.bit_generator.state)

        expected_trigger = bool(shadow.random() < pc)
        if expected_trigger:
            triggered_count += 1
            swap = shadow.random(N_EDGES) < 0.5
            expected_c1: Arch = (
                p2[0] if swap[0] else p1[0],
                p2[1] if swap[1] else p1[1],
                p2[2] if swap[2] else p1[2],
                p2[3] if swap[3] else p1[3],
                p2[4] if swap[4] else p1[4],
                p2[5] if swap[5] else p1[5],
            )
            expected_c2: Arch = (
                p1[0] if swap[0] else p2[0],
                p1[1] if swap[1] else p2[1],
                p1[2] if swap[2] else p2[2],
                p1[3] if swap[3] else p2[3],
                p1[4] if swap[4] else p2[4],
                p1[5] if swap[5] else p2[5],
            )
        else:
            expected_c1, expected_c2 = p1, p2

        c1, c2 = crossover(p1, p2, rng, pc=pc)

        if not (
            isinstance(c1, tuple)
            and isinstance(c2, tuple)
            and is_valid(c1)
            and is_valid(c2)
        ):
            invalid_children += 1

        for idx in range(N_EDGES):
            allowed = {p1[idx], p2[idx]}
            if c1[idx] not in allowed or c2[idx] not in allowed:
                bad_alleles += 1
                break

        if (c1, c2) != (expected_c1, expected_c2):
            incorrect_outputs += 1

    empirical_rate = triggered_count / n_trials
    passed = (
        invalid_children == 0
        and bad_alleles == 0
        and incorrect_outputs == 0
        and abs(empirical_rate - pc) <= tol
    )
    details = (
        f"trials={n_trials}, pc={pc:.2f}, "
        f"empirical_trigger_rate={empirical_rate:.4f} (tol=±{tol:.2f}), "
        f"invalid_children={invalid_children}, "
        f"bad_alleles={bad_alleles}, "
        f"incorrect_outputs={incorrect_outputs}"
    )
    return CheckResult("crossover_validity_and_rate", passed, details)


def check_mutation(
    seed: int = 42,
    n_trials: int = 5000,
    pm: float = 1.0 / N_EDGES,
    tol: float = 0.01,
) -> CheckResult:
    """Verify mutation Arch validity, empirical rate, uniformity, and off-switch."""
    problems: list[str] = []

    # 1. Per-coordinate mutation rate and validity at pm = 1/6.
    rng_rate = make_rngs(seed).variation
    invalid = 0
    mutated_edges = 0

    for _ in range(n_trials):
        parent = _random_arch(rng_rate)
        child = mutate(parent, rng_rate, pm=pm, enabled=True)

        if not (isinstance(child, tuple) and is_valid(child)):
            invalid += 1
            continue

        mutated_edges += sum(c != p for c, p in zip(child, parent))

    empirical_pm = mutated_edges / (n_trials * N_EDGES)
    if invalid:
        problems.append(f"invalid_mutants={invalid}")
    if abs(empirical_pm - pm) > tol:
        problems.append(f"empirical_pm={empirical_pm:.4f} vs pm={pm:.4f} (tol={tol})")

    # 2. pm=1.0: every coordinate changes uniformly to one of the other 4 codes.
    rng_unif = make_rngs(seed + 1).variation
    same_value_resets = 0
    counts = np.zeros((N_OPS, N_OPS), dtype=int)

    for _ in range(n_trials):
        parent = _random_arch(rng_unif)
        child = mutate(parent, rng_unif, pm=1.0, enabled=True)

        if not (isinstance(child, tuple) and is_valid(child)):
            problems.append("invalid architecture at pm=1.0")
            break

        for p, c in zip(parent, child):
            if c == p:
                same_value_resets += 1
            else:
                counts[p, c] += 1

    if same_value_resets:
        problems.append(f"same_value_resets={same_value_resets}")

    max_dev = 0.0
    for old in range(N_OPS):
        row_total = counts[old].sum()
        if row_total == 0:
            continue
        expected = 1.0 / (N_OPS - 1)
        for new in range(N_OPS):
            if new == old:
                continue
            observed = counts[old, new] / row_total
            max_dev = max(max_dev, abs(observed - expected))

    if max_dev > 0.02:
        problems.append(f"non_uniform_replacement max_dev={max_dev:.4f}")

    # 3. pm=0.0: nothing changes.
    rng_zero = make_rngs(seed + 2).variation
    parent = _random_arch(rng_zero)
    if mutate(parent, rng_zero, pm=0.0, enabled=True) != parent:
        problems.append("pm=0 changed the genome")

    # 4. enabled=False: unchanged Arch and zero RNG state advancement or draws.
    rng_a = make_rngs(seed + 1000).variation
    rng_b = make_rngs(seed + 1000).variation

    sample_arch: Arch = (0, 1, 2, 3, 4, 0)
    state_before = copy.deepcopy(rng_a.bit_generator.state)
    off_out = mutate(sample_arch, rng_a, pm=1.0, enabled=False)
    state_after = copy.deepcopy(rng_a.bit_generator.state)

    off_unchanged = off_out == sample_arch and isinstance(off_out, tuple) and is_valid(off_out)
    zero_rng_draws = (
        state_before == state_after
        and bool(np.array_equal(rng_a.random(5), rng_b.random(5)))
    )

    if not off_unchanged:
        problems.append("mutation_off changed the genome")
    if not zero_rng_draws:
        problems.append("mutation_off consumed RNG draws")

    details = (
        f"trials={n_trials}, pm={pm:.4f}, "
        f"empirical_pm={empirical_pm:.4f} (tol=±{tol:.2f}), "
        f"invalid={invalid}, "
        f"same_value_resets={same_value_resets}, "
        f"max_uniformity_dev={max_dev:.4f}, "
        f"mutation_off_unchanged={off_unchanged}, "
        f"zero_rng_draws={zero_rng_draws}"
        + (f"; PROBLEMS: {problems}" if problems else "")
    )
    return CheckResult("mutation_and_off_switch", not problems, details)


def run_all_checks(seeds: list[int], pop_size: int = 40) -> list[CheckResult]:
    base_seed = seeds[0] if seeds else 42
    return [
        check_initialization(seeds=seeds, pop_size=pop_size),
        check_crossover(seed=base_seed),
        check_mutation(seed=base_seed),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run NSGA-II operator and initialization checks."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(30)),
        help="Random seeds for initialization checks (default: 0..29).",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=40,
        help="Initial population size (default: 40).",
    )
    args = parser.parse_args()

    results = run_all_checks(seeds=args.seeds, pop_size=args.pop_size)
    all_passed = True
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"[{status}] {res.name}: {res.details}")
        if not res.passed:
            all_passed = False

    return 0 if all_passed else 1


SEEDS = list(range(30))


def _assert(res: CheckResult) -> None:
    assert res.passed, f"{res.name}: {res.details}"


def test_initialization_and_seed_matching():
    _assert(check_initialization(seeds=SEEDS, pop_size=40))


def test_crossover_validity_and_rate():
    _assert(check_crossover(seed=SEEDS[0]))


def test_mutation_and_off_switch():
    _assert(check_mutation(seed=SEEDS[0]))


if __name__ == "__main__":
    sys.exit(main())