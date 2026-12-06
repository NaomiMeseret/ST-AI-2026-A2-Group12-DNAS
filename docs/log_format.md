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
- Generation 0 is the initial population.
- The main and mutation-off runs of one seed must have the same
  `initial_population_hash`.
- Test accuracy is never logged and never used in search.