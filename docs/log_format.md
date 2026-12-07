# Run log format

The record layout (header, generation, final) is defined in
`docs/interfaces.md`, Section 8. That file is the single source of truth.

## Files
One JSON Lines file per run: `results/raw/<variant>/seed_<NN>.jsonl`
(`<variant>` is `main` or `mutation_off`, `<NN>` is the seed 00-29).
Logs are written by the runner and never edited by hand.

## Reading the logs (for analysis)
- `population` holds architecture encoding indices (0-15624).
- `front` holds row positions inside that generation's population
  (0 to mu-1), not encoding indices.
- `front_F` holds (f1, f2) for the front: f1 is validation error as a
  fraction, f2 is FLOPs in MFLOPs. Both are minimised.
- `mean_pairwise_hamming` is the mean normalized Hamming distance across
  unordered pairs of distinct population architectures.
- `mean_nearest_neighbor_hamming` is the mean, for each distinct architecture,
  of its minimum normalized Hamming distance to another architecture.
- `operation_entropy` contains six values in encoding-position order. Each is
  Shannon entropy divided by `ln(5)`, calculated from operation-code
  frequencies among distinct population architectures.
- Both Hamming fields are 0 when fewer than two distinct architectures exist.
- Generation 0 is the initial population.
- The main and mutation-off runs of one seed must have the same
  `initial_population_hash`.
- Test accuracy is never logged and never used in search.
