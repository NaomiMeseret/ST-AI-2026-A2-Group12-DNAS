# qNEHVI baseline

## Method

`src/algorithms/qnehvi/` implements a shared, discrete qNEHVI loop. Each adapter supplies a canonical key, a numeric feature vector, validation, JSON serialization, candidate generation, and an evaluator returning `(validation_error, FLOPs)`. The loop fits two independent exact `SingleTaskGP` models in a `ModelListGP`; each model uses a Matérn-5/2 covariance with a scalar length scale and BoTorch's standardized outcome transform. It refits the models after each selected batch.

The loop min-max normalizes objectives with the benchmark's saved exact-front bounds, negates them for BoTorch's maximization convention, and transforms the project reference point `(1.1, 1.1)` to `(-1.1, -1.1)`. Candidate selection is discrete: adapters generate valid encodings, the loop filters previously evaluated keys and within-pool repeats, scores eligible encodings with qNEHVI as `q=1` candidates, and greedily selects a batch while adding pending points. If a generated pool has too few candidates, it retries up to ten times; no available candidate is a clear failure. Evaluator caches and counters are reset between seeds while reusing the loaded benchmark API/surrogate object, so one seed's cache does not alter another seed's accounting.


The qNEHVI estimate uses seeded Sobol QMC samples. NumPy generates candidates and PyTorch fitting and baseline pruning are seeded within a local RNG context. The implementation reports `n_calls`, `n_unique`, `n_cache_hits`, `n_proposals`, `n_duplicates`, `n_invalid`, `n_model_fits`, and `n_acquisition_evaluations`. Saved initial observations count toward `n_unique` and the budget, but are not new API calls by this qNEHVI process. Candidate generation, GP fitting, and acquisition scoring do not count toward the benchmark budget.

## Recovery and result records

Each seed directory contains an atomically written `checkpoint.json` and, on completion, `result.json`. A checkpoint carries benchmark, dataset, seed, settings and bounds signature, sealed architecture/objective records, counters, runtime totals, and hypervolume history. Resume validates its signature, each architecture key, validity, duplicates, finite objectives, and a SHA-256 digest per record. Final results preserve every evaluated architecture and both objectives, the final nondominated set, normalized-space hypervolume history, counters, runtime breakdown, objective definition, and adapter metadata. `summary.json` indexes the seed outputs. `experiments/qnehvi/process_results.py` summarizes completed seed files and can calculate HV fractions from a compatible exact-front JSON.

Output roots are separate by benchmark and `mock/` versus `real/`, with UTC timestamped run directories:

```text
results/<benchmark>/qnehvi/{mock,real}/<UTC timestamp>/seed_XX/{checkpoint.json,result.json}
```

## Benchmark status

| Benchmark | Status | Details |
|---|---|---|
| NAS-Bench-101 | Real evaluator integration and qNEHVI smoke/pilot verified | Uses the existing official worker, graph validity/canonical hash, epoch-108 validation repeats averaged by `Evaluator101`, and project-calculated FLOPs. It does not read test accuracy. Saved matched initial records were exported from completed NSGA-II logs. |
| NAS-Bench-201 | Mock tests completed; real execution prepared | The adapter uses the existing evaluator for `cifar10-valid`, `cifar100`, and `ImageNet16-120`. The `.pth` benchmark file is absent from this workspace. Existing exact-front files supply verified normalization bounds; matched initial records are available in the existing run logs. |
| NAS-Bench-301 | Mock adapter tests completed; real execution blocked | Reuses `NB301Evaluator`, whose validation accuracy is surrogate-predicted and whose FLOPs are project-calculated. The local model bundle and exact-front normalization bounds were not found. No matching saved 40-observation NSGA-II initial records were found. |
| EvoXBench C-10/MOP3 | Existing evaluator and five-gene representation mock-tested; real execution blocked | The qNEHVI adapter reuses `src/benchmarks/evoxbench/`. Official package/data, factory, encoding and objective units still require verification. |

For EvoXBench, the requested two-objective experiment is a variant of the official three-objective C-10/MOP3 problem: prediction error and FLOPs only. Parameter count is not included. The existing evaluator's package assumptions remain unverified until the official package/API and data are available.

## Environment

The main `.venv` is Python 3.12.3 with PyTorch 2.5.1, BoTorch 0.12.0, GPyTorch 1.13, and linear_operator 0.5.3. `pip check` passed after installation. These qNEHVI packages were installed only in `.venv`; `.venv-nasbench101` remains the separate TensorFlow 2.21.0 worker environment. BoTorch 0.12 emits its documented numerical warning for `qNoisyExpectedHypervolumeImprovement` and recommends qLogNEHVI; qNEHVI remains the requested primary baseline here. This warning is recorded as a methodological limitation, not suppressed.

## Verification and handoff

The NAS-Bench-101 real smoke and 60-observation pilot completed. The pilot
had 11 nondominated records and a hypervolume fraction of 0.9904506510.
It used earlier unseeded baseline pruning and is a diagnostic result.
The 30-seed real run was interrupted at 615 observations in seed 0.
Its saved checkpoint and previous results remain in
`results/nasbench101/qnehvi/real/20261224T181749Z/`.
There is no completed 30-seed NAS-Bench-101 comparison.

The shared tests use fake benchmark backends. The three assigned real
workflows, their prerequisites, and the commands for Mahi are documented in
[the real experiment handoff](qnehvi_real_experiment_handoff.md).
BoTorch warns about numerical behavior in qNEHVI; the project retains the
agreed acquisition method.

Run the shared tests with `./.venv/bin/python -m unittest tests.algorithms.qnehvi -v`.
The full suite can be run with
`./.venv/bin/python -m unittest discover -s tests -v`.
