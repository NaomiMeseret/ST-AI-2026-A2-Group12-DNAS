# Shared benchmark protocol

## Objective and evaluation contract

Every benchmark run minimizes the same two study objectives, in this order:

1. Validation error, expressed as a fraction in `[0, 1]`.
2. FLOPs, expressed in the project-comparable scale documented by that benchmark adapter.

Each evaluator returns exactly `(validation_error, flops)`. It must return finite values, use the benchmark's validation fidelity, and must not use test accuracy for search or selection. A benchmark adapter is responsible for documented unit conversion before returning the tuple. The EvoXBench FLOPs conversion remains blocked on runtime confirmation in `src/benchmarks/evoxbench/config.py`; its runs must not be described as comparable until that is resolved.

## `BenchmarkSpec`

`src/benchmarks/spec.py` defines the immutable adapter used by generic search code. A spec provides encoding shape and validation, conversion to the evaluator architecture, initial and random sampling, mutation, crossover, repair, feasibility, exact identity, representative selection, default per-gene mutation probability, and an evaluator factory.

The NB201 spec delegates to the existing project functions. `spec=None` and `nb201_spec()` both use the frozen NB201 path to preserve its established RNG draw order and results. NB301 and EvoXBench use exact encoding keys. Class-level deduplication is permitted only when `class_hash_verified` is true; no such equivalence is currently claimed for NB301 or EvoXBench.

## Proposal and budget accounting

All proposed children pass through `process_proposal`: validate, test feasibility, optionally repair, recheck feasibility, then check the cache and evaluate. A failed lookup increments benchmark-call accounting but creates no successful unique evaluation. The prepared sweep uses a class budget on NAS-Bench-201 for every method and exact encoding budgets on NB301/EvoXBench, where no validated equivalence classes are defined. Cache-on budgets count successful unique keys. Cache-off budgets count every proxy lookup, including repeated encodings. The raw proposal cap is checked separately.

For every wrapper run, `check_identities(wrapper)` checks:

`raw proposals = unique entries + repeated proposals + budget refusals + raw-cap refusals + other rejections`

and validates proxy calls, cache hits, and the applicable budget. Cache-off repeats remain distinct calls even though the archive retains one identity entry per encoding.

## Encoding and feasibility

Encoding shape, legal gene values, benchmark-specific feasibility, repair, and class-hash status are owned by each spec. Generic code must not assume six genes, base 5, an NB201 connectivity graph, or genotype-aware selection. Genotype-aware selection is currently NB201-only. MOEA/D is also currently exposed as NB201-only because its specialized implementation has not been adapted to other encoding shapes.

## Experimental scope

Use the same `mu`, `lambda`, crossover probability, per-gene mutation convention, repair/cache mode, proposal safeguard, and seed set across benchmarks where the encoding permits. `run_sweep.py` accepts budgets 100, 1,000, and 5,000 and seed IDs 0–29, validating a concrete config for each run even in dry-run mode. It holds the NSGA generation cap at the protocol's 24 for budgets 100 and 1,000; budget 5,000 uses 124 generations so a population of 40 can produce enough children to reach that larger budget. This is an explicit sweep extension beyond the 24-generation main protocol. All methods in the sweep use the same applicable budget wrapper. Do not run full-scale experiments as part of adapter development. Log benchmark name/version, spec, method, seed, config, objective units, calls, successful unique identities, proposals, and stop reason.

## Code audit recorded before adapter edits

The initial audit found NB201-specific assumptions in `src/search.py` (initialization, validity, representation and population indices), `src/proposal.py` (validity/connectivity/repair), `src/archive/wrapper.py` (canonical hash/representative), `src/baselines/{random_search,regularized_evolution,moead,zc_rank}.py` (encoding sampling and operators), and `src/selection/environmental_selection.py` (six-gene genotype-aware distance). `src/operators/moaco.py`, `src/operators/mopso.py`, and `src/proposal_components.py` are shape-specific extensions and remain NB201-only. The adapter paths are additive; the NB201 default path stays frozen.
