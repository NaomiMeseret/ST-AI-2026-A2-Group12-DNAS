# Shared search interface review

**Status: ready for Naomi's review; sign-off not recorded.**

The merged shared interface keeps the NAS101 `space=` adapter and the new `BenchmarkSpec` adapter as separate, mutually exclusive routes:

```python
run_nsga2(config, evaluator, rngs, logger, *, latency_fn=None, space=None, spec=None)
process_proposal(x, evaluator, counters, *, repair_enabled, cache_enabled=True,
                 repair_rng=None, repair_fn=repair_connectivity, space=None, spec=None)
ClassBudgetWrapper(base, budget, *, mode="class", representative_rule="min_encoding",
                   max_raw_proposals=None, space=None, spec=None, cache_enabled=True)
```

`BenchmarkSpec` supplies validation, architecture conversion, initial/random sampling, mutation, crossover, repair, feasibility, identity/representative functions, mutation default, evaluator factory, and an explicit categorical bit codec. Class-budget mode requires `class_hash_verified=True`; NB301 and EvoXBench use exact encoding identity. NSGA-II's default and `space=` paths remain available. Phase 3 NSGA-II options reject non-NB201 specs instead of routing them through NB201-specific code.

Review requested: confirm the mutually exclusive `space`/`spec` routing, the exact-key policy for NB301/EvoXBench, and the class-budget semantics recorded in `docs/benchmark_protocol.md`. No external message has been sent from this workspace.
