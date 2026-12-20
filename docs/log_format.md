# Run log format

The generation-record layout for NSGA-II is also described in `docs/interfaces.md`
(Section 8). This file covers the whole revision run: all methods, all datasets.

## Files

One run produces two files:

    results/raw/<dataset>/<method>/seed_<NN>.jsonl         run log (JSON Lines)
    results/raw/<dataset>/<method>/seed_<NN>.evals.jsonl   evaluation sidecar

- `<dataset>`: `cifar10`, `cifar100` or `ImageNet16-120`.
- `<method>`: `nsga2_repair`, `nsga2_no_repair`, `nsga2_mutation_off`,
  `nsga2_crossover_off`, `nsga2_cache_off`, `nsga2_diversity` (CIFAR-10 only),
  `random_search`, `rea`, `moead`, `zc_rank`.
- `<NN>`: the seed, `00` to `29`.
- Logs are written by `experiments/run_method.py`, from the configs in
  `configs/revision/<dataset>/<method>.json` (made by `experiments/make_configs.py`).
  They are never edited by hand.
- A log is written to `seed_<NN>.jsonl.part` and renamed only when the run finishes,
  so a crashed run is never mistaken for a complete one.
- Re-running a seed that already exists is skipped unless `--overwrite` is given.
  Logs made with different settings must not be reused: use a fresh folder.
- `python -m analysis.run_check` checks the whole folder and writes
  `results/processed/run_check.txt`.

## Records in a run log

1. **Header** (first line). Keys in the NSGA-II header: `commit`, `config`, `dataset`, `genotype_aware_selection`, `initial_population`, `initial_population_hash`, `seed`, `tested_commit`, `variant`.
   `dataset` is added by the runner. Baselines have their own header with the
   same identifying fields (`seed`, `variant`, `config`, `commit`).
2. **Generation records** (population methods). Keys: `front`, `front_F`, `generation`, `genotype_aware_selection`, `genotype_selection_changes`, `mean_nearest_neighbor_hamming`, `mean_pairwise_hamming`, `n_calls`, `n_duplicates`, `n_infeasible`, `n_invalid`, `n_proposals`, `n_repair_failed`, `n_repaired`, `n_unique`, `operation_entropy`, `population`, `population_F`, `population_n_trials`, `safeguard_hit`.
3. **Final record** (last line). NSGA-II keys: `achieved_unique`, `genotype_selection_changes`, `history`, `n_calls`, `n_duplicates`, `n_infeasible`, `n_invalid`, `n_repair_failed`, `n_repaired`, `stopped_by`, `total_proposals`.
   ZC-Rank adds `n_scored` and `n_queried`, which are logged separately.
   ZC-Rank final record keys: `achieved_unique`, `history`, `n_calls`, `n_duplicates`, `n_infeasible`, `n_invalid`, `n_queried`, `n_repair_failed`, `n_repaired`, `n_scored`, `stopped_by`, `total_proposals`.
   MOEA/D's own last record has keys `achieved_unique`, `history`, `method`, `n_calls`, `n_duplicates`, `n_infeasible`, `n_invalid`, `n_repair_failed`, `n_repaired`, `stopped_by`, `total_proposals`; the runner then appends
   a closing record in the same shape as the other methods (history and repair counters).

Counters in a final record (all methods):
`n_calls` benchmark calls, `n_unique` or `achieved_unique` distinct architectures,
`n_proposals` or `total_proposals`, `n_invalid`, `n_infeasible`, `n_repaired`,
`n_repair_failed`, `n_duplicates`. With the cache off the budget is counted in
`n_calls`, and `achieved_unique` is smaller than the budget.

`stopped_by` is `max_unique`, `max_calls` (cache off), `safeguard`,
`max_generations` or `candidates_exhausted` (ZC-Rank).

## Evaluation sidecar

`seed_<NN>.evals.jsonl` holds one record per benchmark call, in call order. Each record has `index` (encoding index 0-15624), `encoding` (the six operation codes), `f1` (validation error as a fraction) and `f2` (FLOPs in millions). With the cache on, calls and unique architectures are the same. With the cache off, a repeated architecture appears once per call, so the file has as many lines as `n_calls` and at least `achieved_unique`. The 500-evaluation checkpoint is read from its first
500 entries. First record keys: `encoding`, `f1`, `f2`, `index`.
If the sidecar is missing but the run log exists, the runner regenerates it
from the run's own history.

## Reading the logs (for analysis)

- `population` holds architecture encoding indices (0-15624).
- `front` holds row positions inside that generation's population (0 to mu-1),
  not encoding indices.
- `front_F` holds (f1, f2) for the front: f1 is validation error as a fraction,
  f2 is FLOPs in MFLOPs, read per dataset. Both are minimised.
- `mean_pairwise_hamming` is the mean normalized Hamming distance across
  unordered pairs of distinct population architectures.
- `mean_nearest_neighbor_hamming` is the mean, for each distinct architecture,
  of its minimum normalized Hamming distance to another architecture.
- `operation_entropy` contains six values in encoding-position order. Each is
  Shannon entropy divided by `ln(5)`, from operation-code frequencies among
  distinct population architectures.
- Both Hamming fields are 0 when fewer than two distinct architectures exist.
- Generation 0 is the initial population.
- Population methods (NSGA-II variants, REA, MOEA/D) share the same unrepaired
  initial population per seed. `initial_population_hash` must be equal across
  methods for one seed and dataset.
- Scoring uses the non-dominated set of all architectures a run evaluated.
- Test accuracy is never logged and never used in search. Only
  `analysis/test_accuracy.py` reads it, after the runs.
