# Matched HashOn vs HashOff experiment

This experiment separates canonical-class deduplication from mutation and
initialization. Both arms use the same seed-specific 40 encodings, standard
mutation, crossover, repair, evaluator cache setting, proposal safeguard, and
search parameters. The only search setting that differs is `hash_dedup`:

- HashOff uses exact encoding keys and evaluates each distinct encoding once.
- HashOn uses canonical graph-class keys and resolves each class through the
  lowest six-code encoding in that class (`min_encoding`). Its evaluation
  record is reused for every equivalent encoding. The census established that
  equivalent encodings can have different stored records, so this policy is
  explicit and is part of the experiment definition.

Both arms start from the same 40 encodings for each seed. Those populations are
generated once using the deterministic class-distinct initialization and saved
under `results/hash_comparison/initial_populations/`. They are passed directly
to the search loop; the arm does not regenerate or canonicalize its starting
population.

Both arms retain the proposed encoding in the search population. HashOn uses
the class representative for the benchmark record only. This keeps crossover
and mutation operating on the same representation policy in both arms.

## Requirements

Run from the repository root using the project environment and installed
dependencies. The real NAS-Bench-201 file must be present at exactly:

```text
data/NAS-Bench-201-v1_1-096897.pth
```

Check it before starting:

```bash
test -s data/NAS-Bench-201-v1_1-096897.pth && ls -lh data/NAS-Bench-201-v1_1-096897.pth
```

The runner uses the real `NASBench201API` and the shared evaluator with dataset
`cifar10-valid`, `hp="12"`, and validation/FLOPs objectives. It does not use
mock data.

## Run all HashOff seeds 0–29

```bash
./.venv/bin/python -m experiments.hash_comparison.run \
  --variant hash_off \
  --benchmark-file data/NAS-Bench-201-v1_1-096897.pth
```

## Run all HashOn seeds 0–29

```bash
./.venv/bin/python -m experiments.hash_comparison.run \
  --variant hash_on \
  --benchmark-file data/NAS-Bench-201-v1_1-096897.pth
```

Both use 40 parents, 40 offspring, 1,000 unique keys, 24 generations maximum,
10,000 raw proposals maximum, crossover probability 0.9, mutation probability
1/6, mutation enabled, repair enabled, and cache enabled. `experiment_config.json`
records the two full configurations and the representative policy.

## Output layout

```text
results/hash_comparison/
├── experiment_config.json
├── initial_populations/
│   └── seed_00.json ... seed_29.json
├── hash_off/run_logs/
│   ├── seed_00.jsonl ... seed_29.jsonl
│   └── seed_00.evals.jsonl ... seed_29.evals.jsonl
├── hash_on/run_logs/
│   ├── seed_00.jsonl ... seed_29.jsonl
│   └── seed_00.evals.jsonl ... seed_29.evals.jsonl
├── run_results.csv
├── summary.csv
└── metrics.json
```

Each final run JSONL includes its config, initial-population indices and hash,
search history, stopping reason, counters, and a `runtime_seconds` record.
The counters distinguish exact `encoding_duplicates`,
`canonical_equivalence_detections`, `cache_hits`, `unique_evaluations`,
`unique_graph_evaluations`, and `benchmark_calls`. The sidecar preserves each
evaluated architecture and both objective values.

## Resume and completion checks

Rerunning either command skips completed seed logs. If a completed log has no
evaluation sidecar, the runner regenerates it from the recorded run history
without loading or querying the benchmark. It never overwrites an existing run
log or sidecar. A `.part` log or an orphaned sidecar causes a clear error; first
confirm no runner is active, then move the partial artifact to a safe backup
outside `run_logs/` before rerunning that seed command. Do not delete a completed
run to force a rerun. A log that stopped before reaching 1,000 keys is also
preserved and rejected on restart. Back up that log and its sidecar together
before rerunning the command for the remaining seeds.

The analysis command checks all expected seeds, successful 1,000-key stopping,
run histories, matching initial populations, and matching settings before
calculating paired results. It writes all 60 per-run rows, including missing or
incomplete statuses; statistical tests use only complete matched seed pairs
and report their actual pair count.

```bash
./.venv/bin/python -m experiments.hash_comparison.analyze \
  --exact-front results/processed/exact/cifar10.json
```

The exact-front file must exist in the checkout. The analysis uses its saved
normalization bounds and reference front, reference point `(1.1, 1.1)`, and the
repository's HV-fraction/IGD definitions. It uses paired two-sided Wilcoxon
tests, rank-biserial effects, and Holm correction across the nine reported
outcomes. No quality or efficiency conclusion should be made before real runs
complete and the generated reports are reviewed.

## Verify the match

The runner validates each persisted population against its deterministic
seed-specific generation. The run headers record each population and hash. The
analysis refuses to compare a seed if the two headers differ in initial
population or in any config field other than `hash_dedup`; `experiment_config.json`
also preserves the exact configs used. Verify 30 complete rows for each arm and
`matched_complete_pairs=30/30` in the analysis output before reporting results.

To monitor a run from another terminal:

```bash
tail -f results/hash_comparison/hash_off/run_logs/seed_00.jsonl.part
```

For HashOn, substitute `hash_on`. A growing file indicates that the runner is
writing records; a final `.jsonl` file indicates the run log was closed as
complete.
