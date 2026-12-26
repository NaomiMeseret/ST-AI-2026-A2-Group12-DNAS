# Baselines and benchmark support

All methods use the benchmark evaluator contract `(validation_error, flops)`, the same seed streams and budget accounting, and the shared proposal processor where they create proposals.

| Method | NAS-Bench-201 | NAS-Bench-301 | EvoXBench | Notes |
|---|---:|---:|---:|---|
| NSGA-II | Yes | Yes, `spec=nb301_spec()` | Yes, `spec=evoxbench_spec()` | Generic spec path uses the benchmark's own operators and exact encoding identity. |
| Random Search | Yes | Spec-aware runner API | Spec-aware runner API | Uniform random architecture from the spec. |
| Regularized Evolution (REA) | Yes | Spec-aware runner API | Spec-aware runner API | Mutation-only, aging population, same two minimized objectives used for online scaling. |
| MOEA/D | Yes | No | No | Its population/index and shared-process adapter remain NB201-specific. |
| ZC-Rank | Yes, when a complete official score table is available | No | No | No official per-architecture score table is present for NB301 or EvoXBench. Do not synthesize or transfer scores. |
| NSGA-Net-lite | Yes | Yes | Yes | Project-inspired method described below; not a reproduction of NSGA-Net. |

The generic Random Search and REA functions accept `spec=`. Their existing calls without a spec preserve the current NB201 implementation. ZC-Rank's 5,000-encoding NB201 pool has 3,009 canonical classes for seed 0, enough for the existing 1,000-class budget but not 5,000. The sweep planner keeps the original 5,000-candidate sample for budgets 100 and 1,000 and uses a 10,000-candidate sample for budget 5,000. The 30-seed audit finds at least 5,713 connected classes in each 10,000-candidate pool. The exact class count is 8,765 of 15,625 encodings. See `docs/zc_rank_memo.md`.

## NSGA-Net-lite

The paper's method combines multiobjective evolution, crossover/mutation exploration, and exploitation from evaluated history using a Bayesian Network. This project implements a clearly labeled, simpler inspired baseline: NSGA-II environmental selection and the spec's encoding/operators, with one quarter of proposals sampled from a smoothed categorical model over the spec's one-hot bit codec, fitted to the nondominated evaluated history. `exploitation_enabled=False` disables that model proposal branch while preserving the same population size, budgets, proposal cap, and RNG streams. This method does not reproduce NSGA-Net's Bayesian Network, initialization prior, or search-space encoding. See [NSGA-Net (IJCAI 2020)](https://ijcai.org/proceedings/2020/659) and the [GECCO paper](https://www.cs.mun.ca/~banzhaf/papers/GECCO-2019_NSGANet.pdf).

## Runtime boundary

The spec and fake-evaluator tests establish encoding, operator, budget, identity, and determinism behavior without loading benchmark data. Real NB301/EvoX runs still require their local data/dependencies and their benchmark-specific runner setup. EvoXBench's official FLOPs scale must be confirmed before comparative runs; see `src/benchmarks/evoxbench/config.py` and `docs/evoxbench_setup.md`.
