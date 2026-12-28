# NAS-Bench-101 Random Search and Regularized Evolution

## Objective

Prepare Random Search (RS) and Regularized Evolution (REA) baselines for comparison with the completed NAS-Bench-101 NSGA-II-Repair experiment.

## Experimental settings

- Benchmark: official NAS-Bench-101, CIFAR-10, 108 epochs.
- Dataset: `data/nasbench101/nasbench_only108.tfrecord`.
- Seeds: 0–29.
- Budget: 1,000 unique canonical architecture classes per seed, including initialization.
- Objectives: mean validation error over all available 108-epoch repeats and project-calculated network FLOPs, both minimized.
- Use the existing graph validity, repair, canonical hashing, caching and FLOPs conventions from `configs/nasbench101/nsga2_repair.json`.
- Keep test accuracy out of search and selection.

## Implementation

1. Inspect `experiments/nasbench101/run.py`, the NAS-Bench-101 `Space` and evaluator, `src/archive/wrapper.py`, and the existing RS and REA implementations in `src/baselines/`.
2. Reuse the shared baselines where their interfaces support graph architectures. Add a minimal adapter where needed. Preserve the existing NSGA-II-Repair implementation and results.
3. RS must sample valid graphs using the existing graph initialization and repair utilities. Charge only newly evaluated canonical classes.
4. REA must use tournament parent selection, mutation only, and age-based replacement. Use the existing REA fitness and normalization rules. Check the selected tournament setting against the saved NSGA-II experiment protocol and document any required decision.
5. Reuse the official API worker and isolated TensorFlow environment. Average all available validation repeats. Load the benchmark once per process and reset caches and counters per seed.
6. Save each baseline in a separate output directory with a unique run ID. Record seed, configuration, commit, benchmark checksum, evaluated graphs, objectives, proposal and cache counters, stopping reason and runtime. Preserve existing results.
7. Produce per-seed and aggregate tables with mean and sample SD for HV fraction, best validation error, lowest FLOPs, proposals and runtime. Use the existing exact reference and normalization bounds under `results/nasbench101/exhaustive/20261224T135342Z-71ace395/`. Report incomplete seeds explicitly.
8. Compare matched seeds at 1,000 unique classes with the completed NSGA-II-Repair run under `results/nasbench101/20261224T132643Z-499746b3/`. Use the existing paired Wilcoxon and Holm utilities for HV and IGD where available, and document the correction family.

## Verification and handoff

- Add lightweight mock tests for graph sampling, mutation, repair, canonical duplicates, aging replacement, budget accounting and seeded reproducibility.
- Run focused tests and report exact results. Do not start the full benchmark experiments during implementation.
- Provide verified commands for a small smoke run and separate 30-seed RS and REA runs, plus the output paths and analysis command. Confirm the actual CLI arguments before handing them over.
- The real benchmark requires the NAS-Bench-101 environment. Use `NASBENCH101_PYTHON=.venv-nasbench101/bin/python` where required by the existing worker.
- Do not commit or push. Report any missing functionality or unresolved protocol decisions.
