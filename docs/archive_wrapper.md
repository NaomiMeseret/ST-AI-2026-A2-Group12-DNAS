# A2: archive, class budget wrapper, operators

Modules: `src/archive/{flags,wrapper,operators}.py`. Tests: `tests/test_archive_a2.py` (a)-(e), seeds 0-29, mock evaluator.

- `HashFlags(hash_dedup, class_wrapper)`; `hash_dedup=True` requires `class_wrapper=True`. Wrapper mode is `class` if hash_dedup else `encoding` (HashOff).
- `ClassBudgetWrapper(base, budget, mode, representative_rule="min_encoding", max_raw_proposals=None, spec=None, cache_enabled=True)`: the only path to the benchmark. Enforces the applicable budget before every lookup and exposes the evaluator interface (`is_cached/evaluate/n_unique/n_calls/n_trials`). Direct entry: `request(x)`.
- Cache on: repeated keys return the archived record without another lookup and the budget counts unique entries. Cache off: every request re-queries the base evaluator and the budget counts proxy calls; repeated encodings still occupy one identity entry. Failed lookups count as proxy calls and other rejections, but do not create unique entries.
- Counters include `proxy_calls` and `cache_off_relookups` in addition to raw_proposals, unique_evaluations, repeated_proposals, cache_hits, equivalent_reevaluations, refusals, rejections, and failed_mutations. `check_identities(wrapper)` validates raw = unique + repeated + refusals + other rejections, call equality, and the cache-mode-specific budget.
- An optional `BenchmarkSpec` supplies encoding conversion, identity and representative functions. Class mode is rejected unless `class_hash_verified=True`; NB301 and EvoXBench currently use exact encoding identity.
- Representative rule: only `min_encoding` exists. It is fixed at G1 from C2; add a rule to `REPRESENTATIVE_RULES` if the team picks another.
- `mutate_active_edge`: only edges that survive pruning (all six if none do), attempt limit, then a uniformly random unseen class. Each internal attempt is counted by the wrapper; a novel attempt is pre-counted through proposal processing so it is not charged twice. Failed mutations are logged in `failed_mutation_log`. `AllClassesEvaluated` means stop early.
- `initial_population_classes`: Phase 2 draw when hash_dedup is off; when on, 40 distinct classes from one permutation.
- Crossover is unchanged; a child in an archived class is a repeated proposal and costs nothing. Repair stays in `process_proposal`.
- A4 integration is in `src/search.py` behind the Phase 3 config keys. It uses this wrapper for the budget, the existing Phase 2 repair/crossover/mutation when HashOff, MutateActiveEdge when HashOn, and Naomi's constrained selection functions when CDP is enabled.
- The Phase 2 path remains unchanged for configurations that do not contain the Phase 3 keys. A regression test checks populations, evaluation history, proposal count, and all RNG states with the Phase 3 switches explicitly off.
- `ClassBudgetWrapper` supports both cache modes. The wrapper itself reports its configured mode so shared search validation can catch a mismatch.
