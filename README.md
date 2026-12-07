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

This repository implements a discrete NSGA-II search over the NAS-Bench-201
cell space for CIFAR-10. Architectures are evaluated by looking up benchmark
records; the search does not train networks.

## Method

Each architecture is a tuple of six operation codes, in NAS-Bench-201 edge
order. Each code is in `0..4` (none, skip connection, 1x1 convolution, 3x3
convolution, or 3x3 average pooling), giving 15,625 possible encodings.

The search minimizes two objectives:

- `f1`: fractional validation error, `1 - accuracy / 100`.
- `f2`: FLOPs from the benchmark record, retained in the benchmark's MFLOPs
  unit.

The evaluator uses NAS-Bench-201 v1.1, CIFAR-10 validation data, 12-epoch
records, and the available trials for each architecture. Results are cached;
test accuracy is not used by the search.

The default experiment uses a population of 40, 40 offspring per generation,
uniform crossover (`pc=0.9`), and random-reset mutation (`pm=1/6`). It stops at
1,000 unique evaluations, 24 generations, or 10,000 proposals. Main and
mutation-off runs use separate seeded random streams and the same initial
population for matching seeds. Selection uses non-dominated rank, crowding
distance, and elitist environmental selection.

An optional genotype-aware environmental-selection setting breaks crowding
distance ties using architecture Hamming distance. It is off in the standard
main and mutation-off configs. The `p2_V0` config turns it off and `p2_V1`
turns it on for the comparison runs.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/representation/` | Architecture validation, base-5 indices, population encoding, seeded streams, and initialization |
| `src/operators/` | Uniform crossover and random-reset mutation |
| `src/selection/` | Non-dominated sorting, crowding distance, parent selection, and environmental selection |
| `src/benchmark/` | NAS-Bench-201 architecture conversion and cached evaluator |
| `src/search.py` | NSGA-II loop, safeguards, genotype-diversity metrics, and per-generation logging |
| `experiments/run_nsga2.py` | Config-driven experiment runner and JSONL logger |
| `src/analysis/` | Hypervolume processing, paired comparisons, summaries, and figure generation |
| `configs/` | Main, mutation-off, and genotype-aware comparison settings |
| `data/exhaustive_lookup.csv` | Precomputed validation-error and FLOPs lookup for all 15,625 architectures |
| `results/raw/` | Main and mutation-off JSONL run logs |
| `results/p2_comparison/` | V0 and V1 genotype-aware comparison run logs |
| `results/processed/` | Hypervolume trajectories, final fractions, and analysis summaries |
| `results/figures/` | SVG convergence and final-score figures |
| `tests/` | Unit and integration tests |
| `docs/` | Interface and log-format notes, plus a reproduction guide |

## Setup

Install the Python dependencies from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The exhaustive lookup CSV used by analysis is included at
`data/exhaustive_lookup.csv`. The original NAS-Bench-201 v1.1 `.pth` 

## Run tests

From the repository root:

```powershell
python -m pytest -q
```

## Run experiments

Run all seeds listed in a config:

```powershell
python -m experiments.run_nsga2 --config configs/nsga2_main.json
python -m experiments.run_nsga2 --config configs/nsga2_mutation_off.json
```

For a small run, select specific seeds and an output directory:

```powershell
python -m experiments.run_nsga2 --config configs/nsga2_main.json --seeds 0 1 --out results/pilot/main
```

Use `--benchmark PATH` to select a benchmark file outside the default
`data/` location. Existing log files are skipped unless `--overwrite` is
provided. Each run writes JSON Lines records; completed logs are stored under
the configured output directory. 

## Analyze results

Regenerate the main versus mutation-off summaries using the checked-in
exhaustive lookup:

```powershell
python -m src.analysis.analyze_results --precomputed-csv data/exhaustive_lookup.csv
```

Regenerate the V0 versus V1 comparison summaries:

```powershell
python -m src.analysis.analyze_results --raw-dir results/p2_comparison --out-dir results/processed/p2_comparison --variants V0 V1 --precomputed-csv data/exhaustive_lookup.csv
```

Regenerate the main experiment SVG figures from the processed results:

```powershell
python -m src.analysis.make_figures
```

## Results included

30 raw runs for each of `main`, `mutation_off`, `V0`,
and `V1`, along with processed CSV summaries and the Figure 3 and Figure 4
SVGs. The recorded median final hypervolume fractions are 0.99915 for main
and 0.99818 for mutation-off; the paired Wilcoxon test reports `p = 0.0010`.
For the genotype-aware comparison, the medians are 0.99915 for V0 and 0.99882
for V1; the paired test reports `p = 0.5566`. These are descriptive summaries
of the checked-in analysis outputs.

## Logs and reproducibility

Each run log contains its seed, variant, configuration, Git revision, initial
population and hash, generation populations and objectives, Pareto front,
evaluation/proposal counters, stop reason, and genotype-diversity metrics.
Population values are base-5 architecture indices; `front` values are row
indices into that generation's population.

See [docs/log_format.md](docs/log_format.md) for field details and
[docs/reproduction.md](docs/reproduction.md) for reproduction notes. Raw logs
are retained separately from processed outputs. Re-running the search requires
the NAS-Bench `.pth` file; re-running the analysis can use the included
exhaustive lookup CSV.