# Run log format

One JSON Lines file per run: `results/raw/<variant>/seed_<NN>.jsonl`
(`<variant>` is `main` or `mutation_off`). One JSON object per line.
Logs are written by the runner and never edited by hand.

## Record 1: header (exactly one, first line)
| field | meaning |
|---|---|
| type | "header" |
| seed | run seed (0-29) |
| variant | "main" or "mutation_off" |
| config | the full config used, including mutation_enabled |
| commit | git commit hash of the code that ran (added by the runner) |
| initial_population | the 40 starting encodings |
| initial_population_hash | hash of the initial population, used to check that the main and mutation-off runs of one seed start identically |

## Record 2: generation (one per generation, generation 0 = initial population)
| field | meaning |
|---|---|
| type | "generation" |
| generation | 0, 1, 2, ... |
| n_unique | unique architectures evaluated so far |
| n_proposals | proposals made so far |
| population | the 40 survivors (encodings) |
| population_n_trials | benchmark trials available per survivor |
| front | indices into population of the non-dominated survivors |
| front_F | (f1, f2) of those points: f1 = 1 - validation accuracy (fraction), f2 = FLOPs |
| safeguard_hit | true only if the proposal safeguard stopped this generation |
| n_duplicates, n_invalid | cumulative counts (proposed, to be confirmed with Rahel) |

Feven computes hypervolume per generation from `front_F`.

## Record 3: final (exactly one, last line)
| field | meaning |
|---|---|
| type | "final" |
| achieved_unique | unique evaluations reached (target 1000) |
| stopped_by | "max_unique", "max_generations" or "safeguard" |
| safeguard_hit | true if the 10,000-proposal safeguard stopped the run |
| generations_completed | generations finished |
| total_proposals | proposals made |
| n_duplicates, n_invalid | totals (proposed, to be confirmed with Rahel) |

Test accuracy is never logged during search and never used to guide it.