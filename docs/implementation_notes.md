# Phase 3 implementation notes (A2/A4)

## Architecture and archive

The architecture remains a six-integer tuple in the Phase 2 edge order. A1's
`canonical_form` removes `none` edges, prunes intermediate nodes that do not lie
on an input-to-output path, and takes the lexicographically smallest permitted
intermediate-node relabelling. `canonical_hash` is a stable SHA-256 digest of
that form. The evaluated archive keys by canonical hash in class mode and by
the six-code tuple in encoding mode. Each entry stores the actual architecture
looked up and its two objective values. Class mode always looks up the
lexicographically smallest encoding of the class.

`ClassBudgetWrapper` is evaluator-compatible (`evaluate`, `is_cached`,
`n_unique`, `n_calls`, and `n_trials`). New keys are checked against budget B
before the base evaluator is called. Repeats return the archived objective
record without a benchmark call. The wrapper's raw-proposal counters include
normal evaluation requests and internal MutateActiveEdge attempts. Its checked
identities are:

```text
raw proposals = unique evaluations + repeated proposals
              + budget refusals + proposal-cap refusals + other rejections
unique evaluations = benchmark calls <= B
```

The Phase 3 flags are `hash_dedup` and `class_wrapper`. Hash deduplication
requires the class wrapper. With both off, the existing Phase 2 `run_nsga2`
path remains unchanged. With the wrapper on and hashing off, the archive keys
individual encodings. With both on, it keys canonical classes and stores the
minimum-encoding representative.

## Operators and proposal path

Uniform crossover, random-reset mutation, initialization, and connectivity
repair reuse the Phase 2 implementations. With hash deduplication off, these
operators and their random draws are unchanged. With hash deduplication on,
initialization scans one random permutation of all encodings and retains the
first encoding found for each distinct canonical class. MutateActiveEdge
selects only edges that survive canonical pruning; if the graph has no
input-to-output path, all six edges are eligible. Each attempt changes at
least one selected operation to a different code. An archived class is
rejected and retried up to `mutate_attempt_limit` (default 10). If all attempts
repeat, the operator chooses a uniformly random unseen class and returns its
representative. If there are no unseen classes, the run stops with
`all_classes_evaluated`. The usual `process_proposal` path applies connectivity
repair after mutation and before evaluation.

## Search and CDP integration

The public entry point is `src.search.run_nsga2`. Presence of any Phase 3
configuration key (`hash_dedup`, `class_wrapper`, or `cdp_enabled`) selects its
Phase 3 extension; existing Phase 2 configs contain none of these keys and
continue through the original loop.

The optional `latency_fn(architecture)` returns a non-negative latency. With
`cdp_enabled=true`, `latency_cap` is required and violation is
`max(0, latency - latency_cap)`. This adapter permits mock latency in tests.
The real evaluator in this checkout has no verified latency field, so real
latency-constrained search is not claimed. With CDP disabled, the existing
unconstrained sorting, crowding, tournament, and survivor-selection functions
are used. With CDP enabled, the loop calls Naomi's
`constrained_non_dominated_sort`, `crowding_distance_by_front`, and
`constrained_tournament_select`; this module adds environmental survivor
selection by front rank and crowding. Exact crowding ties keep original row
order.

## Complexity facts for D3

Let `S=5^6=15,625` encodings, `C` canonical classes, `B` charged evaluations,
`N` population size, `G` generations, `M` objectives, and `T` the mutation
attempt limit. The cell has fixed `V=4` nodes and `E=6` edges.

| Operation | Time | Extra space |
| --- | ---: | ---: |
| Canonical form/hash for one cell | `O(VE)` reachability plus `O(E)` serialization (constant here) | `O(V+E)` (constant) |
| Build canonical representative table | `O(SVE)` | `O(C)` entries |
| Archive lookup/insert | expected `O(1)` dictionary work after `O(VE)` class hashing | `O(B)` entries |
| Initial distinct-class population | `O(S)` worst case, including permutation | `O(S)` permutation plus `O(N)` output/seen keys |
| One MutateActiveEdge attempt | `O(VE)` active-edge detection plus `O(E)` edits (constant here) | `O(V+E)` |
| One operator call, including retry limit | `O(TVE)`; fallback scan `O(CVE)` | `O(C)` temporary unseen list |
| CDP non-dominated sorting | `O(MN^2)` | `O(N^2)` worst case |
| Crowding over fronts | `O(MN log N)` | `O(N)` |
| One generation (excluding evaluator cost) | `O(MN^2 + lambda*T*V*E + lambda*C*V*E)` worst case | `O(N^2+B+C)` |

The hash costs are constant in this fixed six-edge cell, but the representative
table and random-unseen fallback enumerate the finite search space/classes.
Benchmark call latency is intentionally excluded from the algorithmic bounds.

## D3 technical review checklist

| Check | Evidence | Status |
| --- | --- | --- |
| Canonical equivalence and representative | `tests/test_hashing.py` compares all 15,625 encodings against `tests/hashing_bruteforce.py`; representative and no-path cases are covered. | Verified by the focused hashing suite. |
| Archive identity and budget | `tests/test_archive_a2.py` checks class and encoding modes, equivalent reevaluations, fallback, repeated requests, and budget refusal; `check_identities()` checks the stated count identities. | Verified by archive tests. |
| Mutation and unseen fallback | `active_edges()` and mutation/fallback cases are covered in `tests/test_archive_a2.py`. | Verified by archive tests; all-class stop is tested at the utility level. |
| Phase 2 compatibility | `tests/test_phase2_reference.py` compares populations, evaluation histories, proposal counters, and RNG states for seeds 0–29 with Phase 3 switches off. | Verified against current Phase 2 code; the separate frozen-reference check has an existing no-repair discrepancy. |
| CDP semantics and search integration | Naomi's `tests/test_constrained_selection.py` covers the standalone API; `tests/test_search_phase3.py` covers mock latency and feasible-first survivor selection. | Implemented and tested on mock latency only. |
| Logging and reproducibility | Search logs include enabled flags, violations, per-generation populations, archive counters, and final evaluation history; integration tests repeat seeded runs. | Partially verified; Phase 3 logs are not yet consumed by the benchmark analysis scripts. |
| Configuration and runner wiring | `experiments/run_nsga2.py` and `experiments/run_method.py` now pass optional Phase 3 keys through while leaving Phase 2 configs unchanged. | Code wired; the benchmark runner cannot execute CDP without a verified latency source and cap. |
| Complexity claims | Bounds above reflect the fixed six-edge graph, class table scan, NSGA sorting and crowding implementation. | Reviewed against code; benchmark lookup cost is excluded. |

### Sign-off limits

Do not sign off on real latency-constrained experiments yet. The evaluator and
protocol in this checkout do not supply a verified latency source or `L_max`;
CDP tests use a mock function and make no benchmark latency claim. The full
suite also needs the `nas_201_api` dependency available. The Phase 2 frozen
reference's no-repair fixture disagrees with the current Phase 2 proposal
processor; the Phase 3-off parity test is separate and passes against that
current processor.
