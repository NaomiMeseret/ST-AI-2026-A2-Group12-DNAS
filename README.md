**ADDIS ABABA UNIVERSITY**

**College of Technology and Built Environment**

**School of Information Technology and Engineering**

**Course: Selected Topics in AI | Assignment 2 Phase 2 Submission**

**Project Title**: Multi-Objective Evolutionary Search for Discrete Neural Architectures on NAS-Bench-201

**Selected Algorithm**: NSGA-II (Non-dominated Sorting Genetic Algorithm II)

**Selected Problem & Benchmark**: Problem 01, Discrete Neural Architecture Search, on the NAS-Bench-201 search space (CIFAR-10)

**Group Repository URL**: [https://github.com/NaomiMeseret/ST-AI-2026-A2-Group12-DNAS](https://github.com/NaomiMeseret/ST-AI-2026-A2-Group12-DNAS)

**Group Member Roster & Contribution Matrix:**

| **No.** | **Full Student Name** | **Student ID** | **Assigned Task / Focus Area** | **Contrib. (%)** |
| ------- | --------------------- | -------------- | ------------------------------ | ---------------- |
| 1 | Naomi Meseret Mulatu | UGR/5048/15 | Benchmark evaluator, objectives and cache; problem formulation (3.2); verification of published DARTS-V1 results | 18% |
| 2 | Feven Tewelde Haile | UGR/0805/15 | Related work and Table 1 (2.2–2.5); result statistics, convergence plot and boxplots; limitations (4.3) | 16% |
| 3 | Mahlet Adane Mihret | UGR/7853/15 | Experiment configurations, all runs and logging, DARTS baseline; experimental setup and results (4.1–4.2) | 16% |
| 4 | Meklit Workineh Daba | UGR/3445/15 | Tests, repository, reproduction instructions, archived release and DOI; Abstract, Introduction, 2.1, Conclusion, Open Science, Appendix A; paper assembly and submission | 18% |
| 5 | Milki Legesse Geda | UGR/9040/15 | Non-dominated sorting, crowding distance, environmental selection; NSGA-II selection, algorithm and walkthrough (3.4–3.6) | 16% |
| 6 | Rahel Yabebal Addis | UGR/6200/15 | Representation, initialization, crossover, mutation and search loop; representation and operators (3.3) | 16% |

---

This project implements a discrete NSGA-II search over the NAS-Bench-201
cell space and compares it, under identical rules, with four baselines on
CIFAR-10, CIFAR-100 and ImageNet16-120. Architectures are evaluated by looking
up benchmark records; the search does not train networks. The rules every
method follows are fixed in [docs/protocol.md](docs/protocol.md).

## Methods

| Name | What it is |
| --- | --- |
| NSGA-II-Repair | Main method: NSGA-II with crossover, mutation, cache and repair |
| NSGA-II-NoRepair, -MutationOff, -CrossoverOff, -CacheOff | Ablations: one switch off, everything else identical |
| NSGA-II-Diversity | Genotype-aware selection (Hamming-distance tie-breaking), CIFAR-10 only |
| Random Search (RS) | Uniform random proposals |
| Regularized Evolution (REA) | Population 40, tournament 10, mutation only, equal-weight fitness with online min–max scaling of error and FLOPs |
| MOEA/D | 40 weight vectors, Tchebycheff, neighbourhood 5, same operators and repair |
| ZC-Rank | Scores 5,000 architectures with NASWOT, falling back to SynFlow only if NASWOT coverage is incomplete, then queries the best first |

That is 9 methods on 3 datasets plus NSGA-II-Diversity on CIFAR-10: 28
configurations, 30 seeds each, 840 runs. Earlier CIFAR-10 runs labelled V0 and
V1 are historical (they have no repair) and are not used in the new comparisons.

## Search space and objectives

Each architecture is a tuple of six operation codes in NAS-Bench-201 edge
order, each in `0..4` (none, skip connection, 1x1 convolution, 3x3
convolution, 3x3 average pooling): 15,625 encodings, all valid benchmark
records. An encoding is *feasible* if its non-zero edges contain a path from
node 0 to node 3. This rule is ours, not NAS-Bench-201's. Repair changes one
zero edge to a non-zero operation so that a path exists.

The search minimizes two objectives: `f1`, the fractional validation error
(`1 - accuracy / 100`), and `f2`, FLOPs in the benchmark's MFLOPs unit. It uses
NAS-Bench-201 v1.1, the 12-epoch records and all trials averaged. Test
accuracy never guides the search; `analysis/test_accuracy.py` reads it only
after the runs.

## Common rules

Every proposal of every method goes through one processing function
(`src/proposal.py`): validity, repair, feasibility, cache, evaluate. Every run
has a budget of 1,000 unique evaluations (1,000 benchmark calls with the cache
off), results are also reported at 500, and a run stops after 10,000
proposals. NSGA-II uses population and offspring 40, at most 24 generations,
crossover 0.9 and mutation 1/6. See [docs/protocol.md](docs/protocol.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `docs/protocol.md` | The experiment rules, fixed before any run |
| `src/representation/` | Validation, indices, initialization, seeded streams, feasibility and repair |
| `src/operators/` | Uniform crossover and random-reset mutation |
| `src/selection/` | Non-dominated sorting, crowding distance, parent and environmental selection |
| `src/proposal.py` | The shared processing function and the counters |
| `src/search.py` | NSGA-II loop and per-generation logging |
| `src/baselines/` | Random Search, REA, MOEA/D (and its adapter), ZC-Rank |
| `src/benchmark/` | Benchmark evaluator (three datasets, cache switch) and zero-cost score loader |
| `experiments/` | `run_method.py` (any method), `make_configs.py` (the 28 configs), `run_nsga2.py` |
| `configs/revision/<dataset>/<method>.json` | The 28 configurations |
| `analysis/` | Exact fronts, run check and result processing |
| `paper/figures/` | Vector figures, including the NSGA-II sorting loop and its generating script |
| `src/analysis/` | Phase 1 (CIFAR-10) analysis, kept for the historical runs |
| `results/raw/<dataset>/<method>/` | One `seed_NN.jsonl` log per run (plus `seed_NN.evals.jsonl`) |
| `results/processed/` | Exact fronts, run check and result tables |
| `tests/` | Unit and integration tests |

## Setup, data files, running and analysis

Step-by-step commands are in [docs/reproduction.md](docs/reproduction.md):
installation, the two data files that are not in the repository (the
NAS-Bench-201 benchmark file and the zero-cost score file), the tests, one
run, the full 840-run experiment, and the analysis. In short:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.run_method --config configs/revision/cifar10/nsga2_repair.json --seeds 0 --out results/pilot
```

## Logs and reproducibility

Each run log starts with a header (seed, method, dataset, configuration, commit
hash, initial population and its hash), then one record per generation, and
ends with a record that holds the counters (`n_calls`, `n_unique`,
`n_proposals`, `n_invalid`, `n_infeasible`, `n_duplicates`, `n_repaired`,
`n_repair_failed`), the stop reason and the full evaluation history. See
[docs/log_format.md](docs/log_format.md). Raw logs are never edited.
Re-running the search needs the NAS-Bench-201 `.pth` file; ZC-Rank also needs
the zero-cost score file.

## Credits and license

Zero-cost scores come from NAS-Bench-Suite-Zero (Krishnakumar et al., NeurIPS
2022 Datasets and Benchmarks Track), file `zc_nasbench201.json` of the NASLib
`zerocost` branch; the proxy is NASWOT (Mellor et al., ICML 2021). The code is
released under the MIT License. Code archive: Zenodo, DOI
10.5281/zenodo.24890872.
