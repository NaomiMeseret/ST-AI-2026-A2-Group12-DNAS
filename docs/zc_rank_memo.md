# ZC-Rank support and candidate-pool decision

## Support decision

ZC-Rank is configured only for NAS-Bench-201. The repository has an audited NAS-Bench-201 proxy score table with a tested architecture mapping. No matching official per-architecture proxy score table is provided for NAS-Bench-301 or EvoXBench. Their objective surrogates are not zero-cost proxy tables, and the NAS-Bench-201 scores cannot be reused across search spaces. Therefore the runner rejects ZC-Rank for NB301 and EvoXBench; no fabricated configuration or scores are added.

## NAS-Bench-201 pool sizes

The exact search-space total is 15,625 encodings and 8,765 canonical classes. At the existing `n_scored=5,000`, seed 0 samples 3,009 canonical classes. This is sufficient for the established budget of 1,000 classes. The existing 5,000-score configurations and sample order remain unchanged for budgets 100 and 1,000.

For the new 5,000-class sweep only, `run_sweep.py` increases `n_scored` to 10,000. With the same `make_rngs(seed).variation.choice` call used by ZC-Rank, the audited 30 seeds contain 5,713–5,816 connected canonical classes among those candidates, so each seed has enough distinct feasible classes for the requested budget. A test records this capacity check. Existing 100- and 1,000-budget configs continue to use the original 5,000-candidate sample, so their sample and ranking order stay unchanged.

The score table has 15,625 finite entries for each dataset. Proxy scoring is outside the architecture-query budget; the selected candidate pool is still reported separately from queried candidates.
